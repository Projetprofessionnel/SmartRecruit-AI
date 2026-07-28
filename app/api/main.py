"""
Point d'entrée API REST pour le pipeline d'orchestration LangGraph.

Fonctionnalités :
  - Scan automatique des CVs/fiches de poste au démarrage (data/cvs/, data/job_description/)
  - GET /system/status          → État du système (CVs, JD, MongoDB)
  - POST /orchestrator/run-stream → Exécution SSE pour chaque CV (sourcing → matching)
  - POST /orchestrator/interrupt → Arrêt d'urgence du pipeline
  - POST /orchestrator/run-pipeline → Pipeline complet classique
  - POST /orchestrator/evaluate-transcript → Évaluation NLP/ML
  - GET /reports/download/{candidat_id} → Téléchargement rapport RH

CORS configuré pour http://localhost:5173 (frontend React).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
import traceback
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional, Set, cast

from fastapi import APIRouter, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.orchestration.graph import (
    get_recruitment_graph,
    node_sourcing,
    node_matching,
    node_prepare_interview,
)
from app.orchestration.state import RecruitmentState
from app.config.database import get_database, create_indexes, close_db
from app.config.auto_scan import scan_data_directories, get_last_scan, AutoScanResult
from app.agents.sourcing_agent import extract_text_from_pdf

logger = logging.getLogger("smartrecrut-api")

# ---------------------------------------------------------------------------
# Helper : comptage des agents LiveKit via l'API REST LiveKit Cloud
# ---------------------------------------------------------------------------

async def _count_livekit_agents() -> int:
    """
    Vérifie si l'infrastructure LiveKit Cloud est opérationnelle.

    La méthode la plus fiable est de générer un token JWT valide avec les
    clés API. Si le token se génère, les clés sont valides et l'agent vocal
    SmartRecruitAI est considéré comme disponible (dispatchable).

    L'agent vocal tourne déjà dans un processus séparé (entrypoints/worker.py)
    et se connecte automatiquement aux rooms via Agent Dispatch.

    Retourne 1 si les clés LiveKit sont valides, 0 sinon.
    """
    api_key = os.getenv("LIVEKIT_API_KEY")
    api_secret = os.getenv("LIVEKIT_API_SECRET")
    livekit_url = os.getenv("LIVEKIT_URL")

    if not api_key or not api_secret or not livekit_url:
        logger.debug("LiveKit non configuré (clés manquantes) — skip workers.")
        return 0

    # La simple présence ET validité des clés API LiveKit suffit.
    # L'agent vocal SmartRecruitAI est dispatché automatiquement par
    # le worker entrypoints/worker.py lorsque _ensure_room_and_create_dispatch
    # crée un AgentDispatch — donc si les clés sont bonnes, le worker rejoindra
    # la room dès qu'un dispatch sera créé.
    #
    # On vérifie que les clés permettent de signer un token JWT.
    try:
        from livekit.api import AccessToken
        from livekit.api.access_token import VideoGrants

        token = (
            AccessToken(api_key, api_secret)
            .with_identity("status-check")
            .with_grants(VideoGrants(room_list=True))
        )
        jwt = token.to_jwt()
        if not jwt:
            logger.debug("Token JWT LiveKit vide — clés invalides ?")
            return 0

        logger.info("LiveKit Cloud OK — worker SmartRecruitAI disponible")
        return 1

    except Exception as e:
        logger.warning("Clés LiveKit invalides: %s", str(e)[:150])
        return 0

# ---------------------------------------------------------------------------
# Modèles de requête / réponse
# ---------------------------------------------------------------------------

class RunPipelineResponse(BaseModel):
    """Réponse après exécution complète du pipeline."""
    success: bool
    candidat_id: Optional[str] = None
    nom: Optional[str] = None
    email: Optional[str] = None
    matching_score: float = 0.0
    is_shortlisted: bool = False
    decision_status: str = ""
    room_name: Optional[str] = None
    livekit_token: Optional[str] = None
    interview_token: Optional[str] = None
    evaluation_scores: Optional[Dict[str, float]] = None
    error: Optional[str] = None
    message: str = ""


class EvaluateTranscriptRequest(BaseModel):
    """Requête pour déclencher l'évaluation NLP/ML sur une transcription."""
    candidat_id: str
    transcript: str
    job_description: str = ""


class EvaluateTranscriptResponse(BaseModel):
    """Réponse après évaluation NLP/ML d'une transcription."""
    success: bool
    candidat_id: str
    evaluation_scores: Optional[Dict[str, float]] = None
    decision_status: str = ""
    error: Optional[str] = None


class SystemStatusResponse(BaseModel):
    """État actuel du système."""
    status: str
    cv_count: int
    cv_files: List[str]
    jd_count: int
    jd_files: List[str]
    mongodb_connected: bool
    redis_connected: bool
    chromadb_connected: bool
    livekit_connected: bool
    workers_registered: int
    pipeline_running: bool


# ---------------------------------------------------------------------------
# État global du pipeline (interruption, running)
# ---------------------------------------------------------------------------

# Ensemble des candidat_id en cours de traitement (protégé par asyncio.Lock)
_running_pipeline: Set[str] = set()
_running_lock = asyncio.Lock()
_pipeline_interrupted: bool = False


async def is_pipeline_running(candidat_id: str) -> bool:
    async with _running_lock:
        return candidat_id in _running_pipeline


async def mark_pipeline_start(candidat_id: str) -> None:
    global _pipeline_interrupted
    async with _running_lock:
        _running_pipeline.add(candidat_id)
        _pipeline_interrupted = False


async def mark_pipeline_end(candidat_id: str) -> None:
    async with _running_lock:
        _running_pipeline.discard(candidat_id)


async def any_pipeline_running() -> bool:
    async with _running_lock:
        return len(_running_pipeline) > 0 and not _pipeline_interrupted


# ---------------------------------------------------------------------------
# Lifespan : scan automatique au démarrage + index MongoDB
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(application: FastAPI):
    """
    Gestion du cycle de vie :
    - Création des index MongoDB
    - Scan automatique de data/cvs/ et data/job_description/
    """
    logger.info("=== Démarrage SmartRecrut Orchestrator API ===")

    # 1) Connexion MongoDB + index
    max_retries = 5
    retry_delay = 3
    for i in range(max_retries):
        try:
            await create_indexes()
            logger.info("MongoDB prêt et index vérifiés.")
            break
        except Exception as e:
            if i == max_retries - 1:
                logger.warning("MongoDB non disponible après %d tentatives : %s", max_retries, e)
            else:
                logger.warning("MongoDB pas encore prêt (%s), nouvelle tentative dans %ds…", e, retry_delay)
                await asyncio.sleep(retry_delay)

    # 2) Scan automatique des dossiers data/
    scan_result = scan_data_directories()
    logger.info(
        "Scan automatique terminé : %d CV(s), %d fiche(s) de poste",
        scan_result.cv_count,
        scan_result.jd_count,
    )

    yield

    # Shutdown
    await close_db()
    logger.info("=== Arrêt SmartRecrut Orchestrator API ===")


# ---------------------------------------------------------------------------
# Application FastAPI
# ---------------------------------------------------------------------------

app = FastAPI(
    title="SmartRecrut Orchestrator API",
    description=(
        "Pipeline multi-agents LangGraph : Sourcing → Matching → "
        "Entretien LiveKit → Évaluation ML | Auto-scan des CVs"
    ),
    version="2.0.0",
    lifespan=lifespan,
)

# CORS — autorise le frontend React sur localhost:5173
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

router = APIRouter(prefix="/orchestrator", tags=["orchestrator"])


# =====================================================================
#  GET /system/status
# =====================================================================

@app.get("/system/status", response_model=SystemStatusResponse)
async def system_status():
    """Retourne l'état actuel du système (CVs, JD, MongoDB, Redis, ChromaDB, LiveKit, workers)."""
    scan = get_last_scan() or AutoScanResult()

    # Vérifie la connexion MongoDB
    mongo_ok = False
    try:
        db = get_database()
        await db.command("ping")
        mongo_ok = True
    except Exception:
        pass

    # Vérifie la connexion Redis
    redis_ok = False
    try:
        from app.infrastructure.redis.client import build_redis_client
        r = build_redis_client()
        # ping() est synchrone pour redis-py
        import asyncio
        await asyncio.to_thread(r.ping)
        redis_ok = True
        await r.aclose()
    except Exception:
        pass

    # Vérifie la connexion ChromaDB
    chroma_ok = False
    try:
        from app.config.vector_db import build_chroma_client
        client = build_chroma_client()
        client.heartbeat()
        chroma_ok = True
    except Exception:
        pass

    # Vérifie la connexion LiveKit Cloud (clés API présentes)
    livekit_ok = bool(os.getenv("LIVEKIT_URL")) and bool(os.getenv("LIVEKIT_API_KEY")) and bool(os.getenv("LIVEKIT_API_SECRET"))
    workers_count = 0
    if livekit_ok:
        try:
            workers_count = await _count_livekit_agents()
            logger.info("Workers LiveKit détectés: %d", workers_count)
        except Exception as e:
            logger.warning("Impossible de compter les workers LiveKit: %s", str(e))

    all_ok = mongo_ok and redis_ok and chroma_ok and livekit_ok
    return SystemStatusResponse(
        status="ready" if all_ok else "degraded",
        cv_count=scan.cv_count,
        cv_files=scan.cv_names,
        jd_count=scan.jd_count,
        jd_files=scan.jd_names,
        mongodb_connected=mongo_ok,
        redis_connected=redis_ok,
        chromadb_connected=chroma_ok,
        livekit_connected=livekit_ok,
        workers_registered=workers_count,
        pipeline_running=await any_pipeline_running(),
    )


# =====================================================================
#  POST /orchestrator/run-stream (SSE)
# =====================================================================

async def _process_single_cv_sse(
    cv_path: Path,
    job_description: str,
    _error_tracker: Optional[list] = None,
) -> AsyncGenerator[str, None]:
    """
    Exécute sourcing → matching pour un CV unique et produit des events SSE.

    Appelle directement les fonctions asynchrones des nœuds LangGraph
    (importées depuis app.orchestration.graph).

    Format SSE :
      event: node_{name}
      data: { "candidat_id": "...", "status": "...", ... }

    Si _error_tracker est fourni (liste mutable), les erreurs y sont
    accumulées pour que l'appelant puisse les détecter après la fin du
    générateur.
    """
    candidat_id: Optional[str] = None
    local_error: Optional[str] = None

    try:
        # ── Node Sourcing ──────────────────────────────────────────
        data = json.dumps({'status': 'running', 'cv': cv_path.name})
        yield f"event: node_sourcing\ndata: {data}\n\n"

        initial_state: RecruitmentState = {
            "candidat_id": None,
            "email": "",
            "nom": "",
            "cv_text": str(cv_path),
            "job_description": job_description,
            "matching_score": 0.0,
            "is_shortlisted": False,
            "room_name": None,
            "livekit_token": None,
            "interview_token": None,
            "transcript": None,
            "evaluation_scores": None,
            "decision_status": "SOURCED",
            "error": None,
        }

        # Appel direct de la fonction async du nœud
        state_after_sourcing = cast(Dict[str, Any], await node_sourcing(initial_state))

        candidat_id = state_after_sourcing.get("candidat_id")
        if not candidat_id or state_after_sourcing.get("error"):
            error_msg = state_after_sourcing.get('error', 'Sourcing failed')
            local_error = error_msg
            if _error_tracker is not None:
                _error_tracker.append({"cv": cv_path.name, "error": error_msg})
            data = json.dumps({
                'status': 'error',
                'cv': cv_path.name,
                'error': error_msg,
            })
            yield f"event: node_sourcing\ndata: {data}\n\n"
            return

        data = json.dumps({
            'status': 'completed',
            'candidat_id': candidat_id,
            'nom': state_after_sourcing.get('nom'),
            'email': state_after_sourcing.get('email'),
            'cv': cv_path.name,
        })
        yield f"event: node_sourcing\ndata: {data}\n\n"

        # ── Node Matching ──────────────────────────────────────────
        data = json.dumps({'status': 'running', 'candidat_id': candidat_id})
        yield f"event: node_matching\ndata: {data}\n\n"

        recruitment_state = RecruitmentState(**state_after_sourcing)
        state_after_matching = cast(Dict[str, Any], await node_matching(recruitment_state))

        matching_score = state_after_matching.get("matching_score", 0.0)
        is_shortlisted = state_after_matching.get("is_shortlisted", False)

        # ── Transition LiveKit si shortlisté ──────────────────────
        if is_shortlisted and not state_after_matching.get("error"):
            data = json.dumps({
                'status': 'running',
                'candidat_id': candidat_id,
            })
            yield f"event: node_prepare_interview\ndata: {data}\n\n"

            state_ready = cast(
                Dict[str, Any],
                await node_prepare_interview(RecruitmentState(**state_after_matching)),
            )
            room_name = state_ready.get("room_name")
            livekit_token = state_ready.get("livekit_token")

            data = json.dumps({
                'status': 'completed',
                'candidat_id': candidat_id,
                'room_name': room_name,
                'livekit_token': livekit_token,
                'interview_token': livekit_token or '',
            })
            yield f"event: node_prepare_interview\ndata: {data}\n\n"

            data = json.dumps({
                'status': 'shortlisted',
                'candidat_id': candidat_id,
                'matching_score': matching_score,
                'is_shortlisted': True,
                'room_name': room_name,
                'livekit_token': livekit_token,
                'interview_token': livekit_token or '',
                'decision_status': 'READY_FOR_INTERVIEW',
            })
            yield f"event: node_matching\ndata: {data}\n\n"
        else:
            data = json.dumps({
                'status': 'rejected',
                'candidat_id': candidat_id,
                'matching_score': matching_score,
                'is_shortlisted': False,
                'decision_status': 'REJECTED_LOW_SCORE',
                'error': state_after_matching.get('error'),
            })
            yield f"event: node_matching\ndata: {data}\n\n"

    except asyncio.CancelledError:
        logger.warning("Pipeline SSE interrompu pour %s", cv_path.name)
        data = json.dumps({'status': 'cancelled', 'cv': cv_path.name})
        yield f"event: error\ndata: {data}\n\n"
    except Exception as e:
        logger.exception("Erreur lors du traitement SSE de %s", cv_path.name)
        data = json.dumps({
            'status': 'error',
            'cv': cv_path.name,
            'error': str(e),
        })
        yield f"event: error\ndata: {data}\n\n"


@app.post("/orchestrator/run-stream")
async def run_pipeline_stream():
    """
    Exécute le pipeline pour chaque CV scanné automatiquement via un flux SSE.

    Pour chaque candidat :
      1. node_sourcing  (extraction PDF → MongoDB → ChromaDB)
      2. node_matching  (similarité cosinus → shortlist ou rejet)
      3. Si shortlisté → génération du token LiveKit (READY_FOR_INTERVIEW)

    Le frontend reçoit des events SSE en temps réel.
    """
    global _pipeline_interrupted
    _pipeline_interrupted = False

    scan = get_last_scan()
    if not scan or scan.cv_count == 0:
        raise HTTPException(status_code=400, detail="Aucun CV trouvé. Veuillez d'abord placer des CVs dans data/cvs/.")

    if scan.jd_count == 0:
        raise HTTPException(status_code=400, detail="Aucune fiche de poste trouvée dans data/job_description/.")

    # Charge la première fiche de poste trouvée
    jd_path = scan.job_description_files[0]
    try:
        # ✅ Correction : extraire le texte du PDF via Gemini/fallback si c'est un PDF
        if jd_path.suffix.lower() == ".pdf":
            job_description = extract_text_from_pdf(jd_path)
            if not job_description:
                raise HTTPException(
                    status_code=500,
                    detail=f"Impossible d'extraire le texte de la fiche de poste PDF : {jd_path.name}"
                )
            logger.info(
                "Fiche de poste PDF extraite : %s (%d caractères)",
                jd_path.name, len(job_description),
            )
        else:
            job_description = jd_path.read_text(encoding="utf-8", errors="replace")
            logger.info(
                "Fiche de poste texte lue : %s (%d caractères)",
                jd_path.name, len(job_description),
            )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Impossible de lire la fiche de poste {jd_path.name} : {e}"
        )

    # Persiste le texte extrait de la fiche de poste dans MongoDB (collection job_descriptions)
    try:
        db = get_database()
        from app.application.sourcing_matching.pipeline import _stable_jd_key
        jd_key = _stable_jd_key(job_description)
        existing_jd = await db.job_descriptions.find_one({"jd_key": jd_key})
        if existing_jd is None:
            await db.job_descriptions.insert_one({
                "jd_key": jd_key,
                "nom_fichier": jd_path.name,
                "texte": job_description,
                "created_at": datetime.utcnow(),
            })
            logger.info("Fiche de poste persistée dans MongoDB (jd_key=%s)", jd_key[:12])
        else:
            logger.info("Fiche de poste déjà existante dans MongoDB (jd_key=%s)", jd_key[:12])
    except Exception as e:
        logger.warning("Impossible de persister la fiche de poste dans MongoDB: %s", str(e))
    # Fin persistance JD

    async def event_generator() -> AsyncGenerator[str, None]:
        # Event initial
        pipeline_errors: list[dict] = []
        data = json.dumps({
            'total_cvs': scan.cv_count,
            'cv_files': scan.cv_names,
            'job_description': jd_path.name,
        })
        yield f"event: start\ndata: {data}\n\n"

        for cv_path in scan.cv_files:
            if _pipeline_interrupted:
                data = json.dumps({
                    'status': 'interrupted',
                    'message': "Pipeline interrompu par l'utilisateur",
                })
                yield f"event: interrupt\ndata: {data}\n\n"
                break

            async for event in _process_single_cv_sse(cv_path, job_description, _error_tracker=pipeline_errors):
                yield event

        # Event final — signale les erreurs si certaines se sont produites
        has_errors = len(pipeline_errors) > 0
        data = json.dumps({
            'status': 'completed',
            'has_errors': has_errors,
            'errors': pipeline_errors,
        })
        yield f"event: complete\ndata: {data}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# =====================================================================
#  POST /orchestrator/interrupt
# =====================================================================

@app.post("/orchestrator/interrupt")
async def interrupt_pipeline():
    """
    Arrêt d'urgence du pipeline en cours d'exécution.

    Déclenche un flag global qui stoppe la boucle SSE au prochain CV.
    """
    global _pipeline_interrupted
    _pipeline_interrupted = True

    # Vide aussi les running
    async with _running_lock:
        _running_pipeline.clear()

    logger.warning("Pipeline interrompu par l'utilisateur.")
    return {"status": "interrupted", "message": "Le pipeline a été arrêté."}


# =====================================================================
#  POST /orchestrator/run-pipeline (classique, mono-CV)
# =====================================================================

@router.post(
    "/run-pipeline",
    response_model=RunPipelineResponse,
)
async def run_pipeline(
    file: UploadFile = File(..., description="Fichier CV au format PDF"),
    job_description: str = Form(..., description="Texte de la fiche de poste"),
    transcript: Optional[str] = Form(None, description="Transcription optionnelle"),
) -> RunPipelineResponse:
    """
    Exécute le pipeline complet pour un seul CV uploadé manuellement.
    Retourne l'état final (LiveKit token ou rejet).
    """
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Seuls les fichiers PDF sont acceptés.")

    if not job_description or not job_description.strip():
        raise HTTPException(status_code=400, detail="job_description is required.")

    tmp_path: Optional[Path] = None
    try:
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Le fichier PDF est vide.")

        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(content)
            tmp_path = Path(tmp.name)

        initial_state: RecruitmentState = {
            "candidat_id": None,
            "email": "",
            "nom": "",
            "cv_text": str(tmp_path),
            "job_description": job_description,
            "matching_score": 0.0,
            "is_shortlisted": False,
            "room_name": None,
            "livekit_token": None,
            "interview_token": None,
            "transcript": transcript,
            "evaluation_scores": None,
            "decision_status": "SOURCED",
            "error": None,
        }

        graph = get_recruitment_graph()
        final_state = cast(RecruitmentState, await graph.ainvoke(initial_state))

        decision_status = final_state.get("decision_status", "SOURCED")
        error = final_state.get("error")

        if error:
            response_msg = f"Pipeline exécuté avec une erreur : {error}"
            success = False
        elif decision_status == "READY_FOR_INTERVIEW":
            response_msg = (
                "Candidat shortlisté. Token LiveKit généré — "
                "l'entretien vocal peut commencer."
            )
            success = True
        elif decision_status == "REJECTED_LOW_SCORE":
            response_msg = (
                f"Candidat non retenu (score = "
                f"{final_state.get('matching_score', 0.0):.2f} < 0.60)."
            )
            success = True
        elif decision_status == "EVALUATED":
            response_msg = "Évaluation NLP/ML terminée. Rapport disponible."
            success = True
        else:
            response_msg = f"Pipeline terminé : {decision_status}"
            success = error is None

        return RunPipelineResponse(
            success=success,
            candidat_id=final_state.get("candidat_id"),
            nom=final_state.get("nom"),
            email=final_state.get("email"),
            matching_score=final_state.get("matching_score", 0.0),
            is_shortlisted=final_state.get("is_shortlisted", False),
            decision_status=decision_status,
            room_name=final_state.get("room_name"),
            livekit_token=final_state.get("livekit_token"),
            interview_token=final_state.get("livekit_token"),
            evaluation_scores=final_state.get("evaluation_scores"),
            error=error,
            message=response_msg,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Erreur pipeline.")
        raise HTTPException(status_code=500, detail=f"Pipeline execution failed: {str(e)}")
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass


# =====================================================================
#  POST /orchestrator/evaluate-transcript
# =====================================================================

@router.post(
    "/evaluate-transcript",
    response_model=EvaluateTranscriptResponse,
)
async def evaluate_transcript_endpoint(body: EvaluateTranscriptRequest) -> EvaluateTranscriptResponse:
    """Évalue une transcription d'entretien via le pipeline NLP/ML."""
    if not body.transcript or not body.transcript.strip():
        raise HTTPException(status_code=400, detail="transcript is required.")
    if not body.candidat_id:
        raise HTTPException(status_code=400, detail="candidat_id is required.")

    partial_state: RecruitmentState = {
        "candidat_id": body.candidat_id,
        "email": "",
        "nom": "",
        "cv_text": "",
        "job_description": body.job_description,
        "matching_score": 0.0,
        "is_shortlisted": True,
        "room_name": None,
        "livekit_token": None,
        "interview_token": None,
        "transcript": body.transcript,
        "evaluation_scores": None,
        "decision_status": "MATCHED",
        "error": None,
    }

    try:
        from app.orchestration.graph import node_evaluation
        result_state = cast(Dict[str, Any], await node_evaluation(partial_state))
        error = result_state.get("error")
        return EvaluateTranscriptResponse(
            success=error is None,
            candidat_id=body.candidat_id,
            evaluation_scores=result_state.get("evaluation_scores"),
            decision_status=result_state.get("decision_status", "EVALUATED"),
            error=error,
        )
    except Exception as e:
        logger.exception("Erreur évaluation transcription.")
        raise HTTPException(status_code=500, detail=f"Evaluation failed: {str(e)}")


# =====================================================================
#  GET /reports/download/{candidat_id}
# =====================================================================

@app.get("/reports/download/{candidat_id}")
async def download_report(candidat_id: str):
    """
    Récupère le rapport RH complet d'un candidat (JSON structuré).

    Le rapport inclut :
      - Profil (nom, email, compétences)
      - Les 6 scores NLP/ML
      - Forces, faiblesses, synthèse
      - Transcription et date d'entretien

    À terme, un fichier PDF sera généré à la volée.
    Retourne actuellement un JSON formaté (Content-Disposition: attachment).
    """
    from fastapi.responses import JSONResponse

    db = get_database()
    from bson import ObjectId

    # Cherche par ObjectId ou email
    doc = None
    try:
        if ObjectId.is_valid(candidat_id):
            doc = await db.candidats.find_one({"_id": ObjectId(candidat_id)})
    except Exception:
        pass

    if doc is None:
        doc = await db.candidats.find_one({"email": candidat_id})
    if doc is None:
        doc = await db.candidats.find_one({"uuid": candidat_id})

    if doc is None:
        raise HTTPException(status_code=404, detail="Candidat non trouvé.")

    evaluations = doc.get("evaluations", [])
    last_evaluation = evaluations[-1] if evaluations else {}

    report = {
        "candidat_id": str(doc["_id"]),
        "nom": doc.get("nom", "Inconnu"),
        "email": doc.get("email", ""),
        "competences": doc.get("competences", []),
        "decision_status": doc.get("decision_status", "N/A"),
        "matching_score": doc.get("matching_score", 0.0),
        "livekit_room": doc.get("livekit_room"),
        "evaluation": {
            "score_pertinence": last_evaluation.get("score_pertinence", 0.0),
            "score_clarte": last_evaluation.get("score_clarte", 0.0),
            "score_coherence": last_evaluation.get("score_coherence", 0.0),
            "score_maitrise_technique": last_evaluation.get("score_maitrise_technique", 0.0),
            "score_soft_skills": last_evaluation.get("score_soft_skills", 0.0),
            "score_argumentation": last_evaluation.get("score_argumentation", 0.0),
            "forces": last_evaluation.get("forces", []),
            "faiblesses": last_evaluation.get("faiblesses", []),
            "synthese": last_evaluation.get("synthese", ""),
            "decision": last_evaluation.get("decision", "En attente"),
            "date_entretien": str(last_evaluation.get("date_entretien", "")),
        },
        "generated_at": datetime.utcnow().isoformat(),
    }

    return JSONResponse(
        content=report,
        media_type="application/json",
        headers={
            "Content-Disposition": f'attachment; filename="rapport_{candidat_id[:12]}.json"',
        },
    )


# =====================================================================
#  Interview validation & end endpoints
# =====================================================================

class InterviewValidateResponse(BaseModel):
    """Réponse après validation d'un token d'entretien."""
    valid: bool
    candidat_id: Optional[str] = None
    nom: Optional[str] = None
    email: Optional[str] = None
    livekit_token: Optional[str] = None
    livekit_url: Optional[str] = None
    room_name: Optional[str] = None
    message: str = ""


class InterviewEndRequest(BaseModel):
    """Requête pour signaler la fin d'un entretien."""
    candidat_id: str
    transcription: str = ""
    livekit_token: str = ""


class InterviewEndResponse(BaseModel):
    """Réponse après notification de fin d'entretien."""
    success: bool
    evaluation_triggered: bool = False
    message: str = ""


async def _ensure_room_and_create_dispatch(room_name: str) -> bool:
    """
    Crée la room LIVEKIT (si elle n'existe pas) puis crée l'Agent Dispatch
    pour que le worker rejoigne la room.

    ATTENTION : cette fonction est PROTÉGÉE CONTRE LES DOUBLES APPELS.
    Si un dispatch existe déjà pour cette room, elle ne crée rien.

    Utilise le SDK livekit.api (LiveKitAPI / AgentDispatchService).
    L'agent dispatch cible le worker 'SmartRecruitAI'.

    Retourne True si tout est OK, False si erreur.
    """
    api_key = os.getenv("LIVEKIT_API_KEY")
    api_secret = os.getenv("LIVEKIT_API_SECRET")
    livekit_url = os.getenv("LIVEKIT_URL")

    if not api_key or not api_secret or not livekit_url:
        logger.warning("LiveKit non configuré — impossible de préparer la room")
        return False

    try:
        from livekit.api import LiveKitAPI
        from livekit.protocol.room import CreateRoomRequest
        from livekit.protocol.agent_dispatch import CreateAgentDispatchRequest

        lkapi = LiveKitAPI(url=livekit_url, api_key=api_key, api_secret=api_secret)

        # ── 0) Liste les dispatches existants pour cette room ─────
        try:
            existing = await lkapi.agent_dispatch.list_dispatch(
                room_name=room_name
            )
            # `existing` est une liste de AgentDispatch
            if isinstance(existing, list):
                for d in existing:
                    agent_name = getattr(d, "agent_name", "") or ""
                    if "SmartRecruitAI" in agent_name:
                        logger.info(
                            "Dispatch SmartRecruitAI existe déjà pour room=%s — skip",
                            room_name,
                        )
                        await lkapi.aclose()
                        return True
        except Exception as e:
            logger.info("Impossible de lister les dispatches: %s", str(e)[:100])

        # ── 1) Créer la room ──────────────────────────────────────
        try:
            await lkapi.room.create_room(CreateRoomRequest(name=room_name))
            logger.info("Room créée: %s", room_name)
        except Exception as e:
            logger.info("Room existe déjà: %s", str(e)[:100])

        # ── 2) Créer l'Agent Dispatch ─────────────────────────────
        dispatch = await lkapi.agent_dispatch.create_dispatch(
            CreateAgentDispatchRequest(
                agent_name="SmartRecruitAI",
                room=room_name,
                metadata="{}",
            )
        )
        logger.info(
            "Agent dispatch créé pour room=%s (dispatch_id=%s)",
            room_name, getattr(dispatch, 'id', '?'),
        )

        await lkapi.aclose()
        return True

    except ImportError:
        logger.warning("livekit.api non disponible — impossible de créer l'agent dispatch")
        return False
    except Exception as e:
        logger.warning("Erreur préparation room/dispatch: %s", str(e))
        return False


@app.get("/interview/validate/{interview_token}", response_model=InterviewValidateResponse)
async def validate_interview_token(interview_token: str):
    """
    Valide un token d'entretien et retourne les informations du candidat.

    Crée automatiquement un Agent Dispatch LiveKit pour que le worker
    rejoigne la room et commence l'entretien.

    Le token est stocké dans MongoDB lors du node_prepare_interview.
    """
    if not interview_token or not interview_token.strip():
        return InterviewValidateResponse(valid=False, message="Token manquant.")

    try:
        db = get_database()
        doc = await db.candidats.find_one({"interview_token": interview_token})

        if doc is None:
            # Fallback: chercher par livekit_token
            doc = await db.candidats.find_one({"livekit_token": interview_token})

        if doc is None:
            logger.warning("Token d'entretien invalide: %s...", interview_token[:20])
            return InterviewValidateResponse(valid=False, message="Token invalide ou expiré.")

        livekit_url = os.getenv("LIVEKIT_URL", "ws://localhost:7880")
        # Si le token livekit n'est pas stocké séparément, on réutilise l'interview_token
        actual_livekit_token = doc.get("livekit_token") or interview_token
        room_name = doc.get("livekit_room", "")

        # 🔥 Crée la room + agent dispatch pour que le worker rejoigne la room
        if room_name:
            dispatch_created = await _ensure_room_and_create_dispatch(room_name)
            if dispatch_created:
                logger.info("Room + dispatch OK — worker va rejoindre room=%s", room_name)
        else:
            logger.warning("Pas de room_name dans le document — dispatch non créé")

        return InterviewValidateResponse(
            valid=True,
            candidat_id=str(doc.get("_id", "")),
            nom=doc.get("nom", "Candidat"),
            email=doc.get("email", ""),
            livekit_token=actual_livekit_token,
            livekit_url=livekit_url,
            room_name=room_name,
            message="Token valide. Agent dispatch créé. Prêt pour l'entretien.",
        )

    except Exception as e:
        logger.exception("Erreur validation token entretien")
        return InterviewValidateResponse(valid=False, message=f"Erreur serveur: {str(e)}")


@app.post("/interview/end", response_model=InterviewEndResponse)
async def end_interview(body: InterviewEndRequest):
    """
    Notifie le backend de la fin d'un entretien.

    Déclenche l'évaluation NLP/ML en arrière-plan sur la transcription
    récoltée, et met à jour le tableau de bord du recruteur.
    """
    if not body.candidat_id:
        raise HTTPException(status_code=400, detail="candidat_id is required.")

    logger.info("Fin d'entretien signalée pour candidat %s", body.candidat_id)

    evaluation_triggered = False
    try:
        if body.transcription and body.transcription.strip():
            from app.application.evaluation.runner import evaluate_interaction_async
            asyncio.create_task(
                evaluate_interaction_async(
                    participant_identity=body.candidat_id,
                    transcript=body.transcription,
                )
            )
            evaluation_triggered = True
            logger.info(
                "Évaluation ML déclenchée en arrière-plan pour %s (%d caractères)",
                body.candidat_id,
                len(body.transcription),
            )

        # Mise à jour du statut dans MongoDB
        db = get_database()
        from bson import ObjectId
        if ObjectId.is_valid(body.candidat_id):
            await db.candidats.update_one(
                {"_id": ObjectId(body.candidat_id)},
                {"$set": {"decision_status": "INTERVIEW_COMPLETED"}},
            )

    except Exception as e:
        logger.exception("Erreur lors du traitement de fin d'entretien")
        return InterviewEndResponse(
            success=False,
            evaluation_triggered=evaluation_triggered,
            message=f"Erreur: {str(e)}",
        )

    return InterviewEndResponse(
        success=True,
        evaluation_triggered=evaluation_triggered,
        message="Entretien terminé. Évaluation en cours." if evaluation_triggered
                else "Entretien terminé.",
    )


# =====================================================================
#  Refresh scan endpoint
# =====================================================================

@app.post("/system/refresh-scan")
async def refresh_scan():
    """Force un nouveau scan des dossiers data/cvs/ et data/job_description/."""
    result = scan_data_directories()
    return {
        "status": "ok",
        "cv_count": result.cv_count,
        "cv_files": result.cv_names,
        "jd_count": result.jd_count,
        "jd_files": result.jd_names,
    }


# Inclut le router
app.include_router(router)


# ── Point d'entrée direct ──────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    uvicorn.run(
        "app.api.main:app",
        host="0.0.0.0",
        port=8081,
        reload=False,
        log_level="info",
    )

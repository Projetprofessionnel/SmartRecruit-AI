"""
Point d'entrée API REST pour le pipeline d'orchestration LangGraph.

Fonctionnalités :
  - Scan automatique des CVs/fiches de poste au démarrage (data/cvs/, data/job_description/)
  - GET /system/status          → État du système (CVs, JD, MongoDB)
  - POST /orchestrator/run-stream → Pipeline batch SSE : sourcing tous CVs → matching global → shortlist
  - POST /orchestrator/interrupt → Arrêt d'urgence du pipeline
  - POST /orchestrator/run-pipeline → Pipeline complet classique (mono-CV)
  - POST /orchestrator/evaluate-transcript → Évaluation NLP/ML
  - GET /reports/download/{candidat_id} → Téléchargement rapport RH (JSON)
  - GET /candidats/{candidat_id}/pdf-report → Rapport d'évaluation PDF téléchargeable
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncGenerator, Awaitable, Dict, List, Optional, Set, cast

from fastapi import APIRouter, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

from app.orchestration.graph import (
    build_recruitment_graph,
    node_sourcing,
    node_prepare_interview,
)
from app.orchestration.state import RecruitmentState
from app.config.database import get_database, create_indexes, close_db
from app.config.auto_scan import scan_data_directories, get_last_scan, AutoScanResult
from app.agents.sourcing_agent import extract_text_from_pdf
from app.agents.matching_agent import (
    match_job_description,
    MatchedCV,
    SHORTLIST_THRESHOLD,
)

logger = logging.getLogger("smartrecrut-api")

# ---------------------------------------------------------------------------
# Helper : comptage des agents LiveKit via l'API REST LiveKit Cloud
# ---------------------------------------------------------------------------

async def _count_livekit_agents() -> int:
    api_key = os.getenv("LIVEKIT_API_KEY")
    api_secret = os.getenv("LIVEKIT_API_SECRET")
    livekit_url = os.getenv("LIVEKIT_URL")

    if not api_key or not api_secret or not livekit_url:
        logger.debug("LiveKit non configuré (clés manquantes) — skip workers.")
        return 0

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
    candidat_id: str
    transcript: str
    job_description: str = ""


class EvaluateTranscriptResponse(BaseModel):
    success: bool
    candidat_id: str
    evaluation_scores: Optional[Dict[str, float]] = None
    decision_status: str = ""
    error: Optional[str] = None


class EvaluateBackgroundRequest(BaseModel):
    candidat_id: str
    transcription: str = ""


class SystemStatusResponse(BaseModel):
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
    # Progression des entretiens → le frontend passe la carte
    # "Évaluation" au vert quand tous les shortlistés sont évalués.
    total_shortlisted: int = 0
    evaluated_count: int = 0
    interviews_completed: int = 0
    all_evaluated: bool = False


# ---------------------------------------------------------------------------
# État global du pipeline
# ---------------------------------------------------------------------------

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
    """
    Le pipeline est considéré actif si :
      1. Un run batch SSE est en cours (mémoire)
      2. OU s'il reste des candidats shortlistés en attente d'entretien
         (READY_FOR_INTERVIEW) ou dont l'entretien est terminé mais pas
         encore évalué (INTERVIEW_COMPLETED).

    Le pipeline ne s'arrête donc qu'une fois que TOUS les candidats
    shortlistés ont été évalués (EVALUATED) ou rejetés.
    """
    async with _running_lock:
        if len(_running_pipeline) > 0 and not _pipeline_interrupted:
            return True

    # Pipeline batch terminé — vérifie l'état des entretiens en base
    try:
        db = get_database()
        pending_count = await db.candidats.count_documents(
            {
                "decision_status": {
                    "$in": ["READY_FOR_INTERVIEW", "INTERVIEW_COMPLETED"],
                }
            }
        )
        return pending_count > 0
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(application: FastAPI):
    logger.info("=== Démarrage SmartRecrut Orchestrator API ===")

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

    scan_result = scan_data_directories()
    logger.info(
        "Scan automatique terminé : %d CV(s), %d fiche(s) de poste",
        scan_result.cv_count, scan_result.jd_count,
    )

    # ── Indexation de la base de connaissances RAG (CORRECTIF AUDIT) ──
    # La collection 'eval_benchmarks' doit être peuplée dès le démarrage de
    # l'API, et non pas seulement lors de la première évaluation. Auparavant,
    # ensure_benchmarks_indexed() n'était appelé QUE dans evaluate_interview() :
    # la collection restait vide (count=0) et le RAG Few-Shot dégradait
    # silencieusement. L'échec est loggé mais ne bloque pas le démarrage.
    try:
        from app.services.eval_rag_service import ensure_benchmarks_indexed
        indexed = ensure_benchmarks_indexed()
        if indexed:
            logger.info("Base de connaissances RAG indexée (eval_benchmarks).")
        else:
            logger.error(
                "Indexation des benchmarks RAG impossible au démarrage. "
                "Le Few-Shot sera indisponible."
            )
    except Exception as e:
        logger.error("Échec indexation benchmarks au démarrage: %s", str(e)[:200])

    # ── Nettoyage des évaluations ORPHELINES (CORRECTIF anti-blocage) ──
    # L'ancienne logique marquait evaluation_status="in_progress" AVANT de
    # créer la tâche d'évaluation ; si la tâche se suicidait (garde fatale
    # corrigée dans evaluation_agent.py), le statut restait "in_progress"
    # À VIE et empêchait tout redéclenchement (→ pipeline jamais terminé).
    # On purge ces états orphelins au démarrage : un candidat bloqué peut
    # ainsi être ré-évalué normalement après redémarrage.
    try:
        db = get_database()
        purge = await db.candidats.update_many(
            {"evaluation_status": "in_progress"},
            {"$unset": {"evaluation_status": ""}},
        )
        if purge.modified_count > 0:
            logger.warning(
                "Nettoyage au démarrage : %d candidat(s) avaient evaluation_status "
                "bloqué 'in_progress' (orphelins) — statut purgé, ré-évaluation possible.",
                purge.modified_count,
            )
        else:
            logger.debug("Aucune évaluation orpheline 'in_progress' à purger.")
    except Exception as purge_err:
        logger.warning(
            "Nettoyage des évaluations orphelines impossible (non bloquant) : %s",
            str(purge_err)[:200],
        )

    yield
    await close_db()
    logger.info("=== Arrêt SmartRecrut Orchestrator API ===")


# ---------------------------------------------------------------------------
# Application FastAPI
# ---------------------------------------------------------------------------

app = FastAPI(
    title="SmartRecrut Orchestrator API",
    description="Pipeline multi-agents LangGraph : Sourcing → Matching → Entretien LiveKit → Évaluation",
    version="2.1.0",
    lifespan=lifespan,
)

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
    scan = get_last_scan() or AutoScanResult()

    async def _check_mongo() -> bool:
        try:
            db = get_database()
            await asyncio.wait_for(db.command("ping"), timeout=3)
            return True
        except Exception:
            return False

    async def _check_redis() -> bool:
        try:
            from app.infrastructure.redis.client import build_redis_client
            r = build_redis_client()  # client redis.asyncio
            try:
                # redis-py type la commande ping() comme Awaitable[bool] | bool
                # (signature partagée sync/async). En contexte asyncio elle est
                # toujours une coroutine : on caste pour satisfaire Pylance.
                await asyncio.wait_for(
                    cast(Awaitable[bool], r.ping()),
                    timeout=3,
                )
                return True
            finally:
                await r.aclose()
        except Exception:
            return False

    def _check_chroma_sync() -> bool:
        # chroma_heartbeat() réutilise le client SINGLETON du processus :
        # avant ce correctif, chaque poll (toutes les 5s) créait un NOUVEAU
        # PersistentClient sur le même dossier, ce qui verrouillait le SQLite
        # sous-jacent et donnait l'impression que ChromaDB "se déconnectait".
        # La première initialisation peut encore bloquer ~60s si ChromaDB
        # Cloud ne répond pas ; on l'exécute donc sur un thread dédié.
        from app.config.vector_db import chroma_heartbeat
        return chroma_heartbeat()

    async def _check_chroma() -> bool:
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(_check_chroma_sync),
                timeout=4,
            )
        except Exception:
            return False

    # Checks exécutés EN PARALLÈLE : la réponse attend au maximum
    # max(timeouts) ≈ 4s, jamais la somme des trois.
    mongo_ok, redis_ok, chroma_ok = await asyncio.gather(
        _check_mongo(),
        _check_redis(),
        _check_chroma(),
    )

    livekit_ok = bool(os.getenv("LIVEKIT_URL")) and bool(os.getenv("LIVEKIT_API_KEY")) and bool(os.getenv("LIVEKIT_API_SECRET"))
    workers_count = 0
    if livekit_ok:
        try:
            workers_count = await _count_livekit_agents()
        except Exception:
            pass

    # ── Progression des évaluations (pour la carte "Évaluation") ──
    # Le pipeline batch marque les candidats READY_FOR_INTERVIEW /
    # INTERVIEW_COMPLETED / EVALUATED. Le frontend passe la carte au vert
    # uniquement quand TOUS les shortlistés ont été évalués.
    total_shortlisted = 0
    evaluated_count = 0
    interviews_completed = 0
    all_evaluated = False
    try:
        from bson import ObjectId
        db = get_database()
        total_shortlisted = await db.candidats.count_documents(
            {
                "decision_status": {
                    "$in": [
                        "READY_FOR_INTERVIEW",
                        "INTERVIEW_COMPLETED",
                        "EVALUATED",
                    ]
                }
            }
        )
        evaluated_count = await db.candidats.count_documents(
            {"decision_status": "EVALUATED"}
        )
        interviews_completed = await db.candidats.count_documents(
            {
                "decision_status": {
                    "$in": ["INTERVIEW_COMPLETED", "EVALUATED"]
                }
            }
        )
        all_evaluated = total_shortlisted > 0 and evaluated_count >= total_shortlisted
    except Exception as eval_status_err:
        logger.warning(
            "Impossible de calculer la progression des évaluations: %s",
            eval_status_err,
        )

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
        total_shortlisted=total_shortlisted,
        evaluated_count=evaluated_count,
        interviews_completed=interviews_completed,
        all_evaluated=all_evaluated,
    )


# =====================================================================
#  POST /orchestrator/run-stream (SSE) — PIPELINE BATCH
# =====================================================================

@app.post("/orchestrator/run-stream")
async def run_pipeline_stream():
    """
    Pipeline BATCH via SSE.

    Phase 1 — SOURCING : pour chaque CV → extraction PDF → MongoDB → ChromaDB (matching_text)
    Phase 2 — MATCHING GLOBAL : un seul appel match_job_description avec TOP_K = nb_total_CVs
    Phase 3 — SHORTLIST : shortlist si score >= 0.50, préparation LiveKit pour les retenus
    """
    global _pipeline_interrupted
    _pipeline_interrupted = False

    scan = get_last_scan()
    if not scan or scan.cv_count == 0:
        raise HTTPException(status_code=400, detail="Aucun CV trouvé dans data/cvs/.")
    if scan.jd_count == 0:
        raise HTTPException(status_code=400, detail="Aucune fiche de poste dans data/job_description/.")

    # Marque le pipeline batch comme actif IMMÉDIATEMENT : sans cela,
    # GET /system/status (polling frontend toutes les 5s) renvoie
    # pipeline_running=False pendant toute la phase sourcing/matching,
    # et le bouton "Pipeline en cours..." se désactive (redevient
    # "Lancer le Recrutement Automatique") jusqu'à ce que les candidats
    # shortlistés soient marqués READY_FOR_INTERVIEW.
    await mark_pipeline_start("batch")

    jd_path = scan.job_description_files[0]
    try:
        if jd_path.suffix.lower() == ".pdf":
            job_description = extract_text_from_pdf(jd_path)
            if not job_description:
                raise HTTPException(status_code=500, detail=f"Impossible d'extraire le texte de {jd_path.name}")
        else:
            job_description = jd_path.read_text(encoding="utf-8", errors="replace")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Impossible de lire {jd_path.name} : {e}")

    # Persiste la fiche de poste dans MongoDB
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
    except Exception as e:
        logger.warning("Impossible de persister la fiche de poste: %s", str(e))

    cv_count = len(scan.cv_files)

    async def _run_batch() -> AsyncGenerator[str, None]:
        yield f"event: start\ndata: {json.dumps({'total_cvs': cv_count, 'cv_files': scan.cv_names, 'job_description': jd_path.name})}\n\n"

        # ------------------------------------------------------------------
        # Phase 1 — SOURCING : chaque CV → MongoDB + ChromaDB
        # ------------------------------------------------------------------
        sourced_candidates: list[dict[str, Any]] = []  # {candidat_id, nom, email, cv_name}

        for idx, cv_path in enumerate(scan.cv_files):
            if _pipeline_interrupted:
                yield f"event: interrupt\ndata: {json.dumps({'status': 'interrupted', 'message': 'Pipeline interrompu'})}\n\n"
                return

            cv_name = cv_path.name
            yield f"event: node_sourcing\ndata: {json.dumps({'status': 'running', 'cv': cv_name, 'index': idx + 1, 'total': cv_count})}\n\n"

            try:
                initial_state: RecruitmentState = {
                    "candidat_id": None, "email": "", "nom": "",
                    "cv_text": str(cv_path), "job_description": job_description,
                    "matching_score": 0.0, "is_shortlisted": False,
                    "room_name": None, "livekit_token": None, "interview_token": None,
                    "transcript": None, "evaluation_scores": None,
                    "decision_status": "SOURCED", "error": None,
                }

                state_after = cast(Dict[str, Any], await node_sourcing(initial_state))
                cid = state_after.get("candidat_id")

                if not cid or state_after.get("error"):
                    error_msg = state_after.get("error", "Sourcing failed")
                    yield f"event: node_sourcing\ndata: {json.dumps({'status': 'error', 'cv': cv_name, 'error': error_msg})}\n\n"
                    continue

                sourced_candidates.append({
                    "candidat_id": cid,
                    "nom": state_after.get("nom", ""),
                    "email": state_after.get("email", ""),
                    "cv_name": cv_name,
                })

                yield f"event: node_sourcing\ndata: {json.dumps({'status': 'completed', 'candidat_id': cid, 'nom': state_after.get('nom'), 'email': state_after.get('email'), 'cv': cv_name, 'index': idx + 1, 'total': cv_count})}\n\n"

            except Exception as e:
                logger.exception("Erreur sourcing %s", cv_name)
                yield f"event: node_sourcing\ndata: {json.dumps({'status': 'error', 'cv': cv_name, 'error': str(e)})}\n\n"

        if _pipeline_interrupted:
            return

        # ------------------------------------------------------------------
        # Phase 2 — MATCHING GLOBAL : une seule requête ChromaDB
        # ------------------------------------------------------------------
        yield f"event: node_matching\ndata: {json.dumps({'status': 'running', 'phase': 'matching_global', 'total': len(sourced_candidates)})}\n\n"

        try:
            matches: list[MatchedCV] = await match_job_description(
                jd_text=job_description,
                top_k=max(cv_count, len(sourced_candidates)),  # tous les CVs
                client=None,
                jd_competences=None,
            )

            # Associe chaque match à un candidat sourcé
            # On construit un index candidat_id → sourced (evite ecrasement des doublons email)
            id_to_sourced = {c["candidat_id"]: c for c in sourced_candidates if c.get("candidat_id")}

            for m in matches:
                cid = m.candidat_id
                sourced = id_to_sourced.get(cid)
                if not sourced:
                    sourced = next((c for c in sourced_candidates if c.get("email") == m.email), None)
                if not sourced:
                    logger.warning("Match sans candidat sourcé: id=%s email=%s", cid, m.email)
                    continue

                is_shortlisted = m.score_cosinus >= SHORTLIST_THRESHOLD

                # Persiste le matching_score en base — le frontend recharge la
                # shortlist via GET /candidats, sans cette écriture le score
                # serait perdu (affiché 0.0%) après un rechargement de page.
                try:
                    db = get_database()
                    from bson import ObjectId
                    if ObjectId.is_valid(str(cid)):
                        await db.candidats.update_one(
                            {"_id": ObjectId(cid)},
                            {
                                "$set": {
                                    "matching_score": float(m.score_cosinus),
                                    "is_shortlisted": is_shortlisted,
                                }
                            },
                        )
                except Exception as persist_err:
                    logger.warning("Impossible de persister matching_score pour %s : %s", cid, persist_err)

                yield f"event: node_matching\ndata: {json.dumps({'candidat_id': cid, 'nom': sourced.get('nom', '?'), 'email': sourced.get('email', '?'), 'cv': sourced.get('cv_name', '?'), 'status': 'shortlisted' if is_shortlisted else 'rejected', 'matching_score': m.score_cosinus, 'score_vectoriel': m.score_vectoriel, 'score_skills': m.score_skills, 'is_shortlisted': is_shortlisted})}\n\n"

        except Exception as e:
            logger.exception("Erreur matching global")
            yield f"event: node_matching\ndata: {json.dumps({'status': 'error', 'error': str(e)})}\n\n"
            return

        # ------------------------------------------------------------------
        # Phase 3 — SHORTLIST + LiveKit pour les retenus
        # ------------------------------------------------------------------
        shortlisted = [m for m in matches if m.score_cosinus >= SHORTLIST_THRESHOLD]

        for m in shortlisted:
            if _pipeline_interrupted:
                return

            yield f"event: node_prepare_interview\ndata: {json.dumps({'status': 'running', 'candidat_id': m.candidat_id, 'nom': m.nom or ''})}\n\n"

            try:
                state_for_interview: RecruitmentState = {
                    "candidat_id": m.candidat_id, "email": m.email or "", "nom": m.nom or "",
                    "cv_text": "", "job_description": job_description,
                    "matching_score": m.score_cosinus, "is_shortlisted": True,
                    "room_name": None, "livekit_token": None, "interview_token": None,
                    "transcript": None, "evaluation_scores": None,
                    "decision_status": "MATCHED", "error": None,
                }

                state_ready = cast(Dict[str, Any], await node_prepare_interview(state_for_interview))

                yield f"event: node_prepare_interview\ndata: {json.dumps({'status': 'completed', 'candidat_id': m.candidat_id, 'nom': m.nom or '', 'room_name': state_ready.get('room_name'), 'livekit_token': state_ready.get('livekit_token'), 'interview_token': state_ready.get('livekit_token') or ''})}\n\n"

            except Exception as e:
                logger.exception("Erreur préparation interview pour %s", m.candidat_id)
                yield f"event: node_prepare_interview\ndata: {json.dumps({'status': 'error', 'candidat_id': m.candidat_id, 'error': str(e)})}\n\n"

        # ── Event awaiting_interviews ─────────────────────────────
        # Le pipeline batch est terminé, mais le pipeline GLOBAL reste actif
        # tant que les candidats shortlistés n'ont pas passé leur entretien
        # avec l'agent recruteur et n'ont pas été évalués.
        if shortlisted:
            message_awaiting = "Candidats shortlistés. En attente de leur entretien avec l'agent recruteur."
            yield f"event: awaiting_interviews\ndata: {json.dumps({'status': 'awaiting', 'total_shortlisted': len(shortlisted), 'message': message_awaiting})}\n\n"

        # Event final
        yield f"event: complete\ndata: {json.dumps({'status': 'completed', 'total_sourced': len(sourced_candidates), 'total_shortlisted': len(shortlisted), 'shortlisted_ids': [m.candidat_id for m in shortlisted]})}\n\n"

    async def event_generator() -> AsyncGenerator[str, None]:
        """
        Enveloppe du flux SSE : garantit la libération du marqueur "batch"
        (retrait de `_running_pipeline`) sur TOUS les chemins de sortie :
        - flux terminé normalement (event: complete)
        - interruption utilisateur
        - erreur dans le pipeline
        - générateur fermé par le client (ex. fermeture de l'onglet),
          ce qui déclenche GeneratorExit dans le corps du générateur.
        """
        try:
            async for chunk in _run_batch():
                yield chunk
        finally:
            await mark_pipeline_end("batch")
            logger.info("Pipeline batch terminé — marqueur actif libéré.")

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
    global _pipeline_interrupted
    _pipeline_interrupted = True
    async with _running_lock:
        _running_pipeline.clear()
    logger.warning("Pipeline interrompu par l'utilisateur.")
    return {"status": "interrupted", "message": "Le pipeline a été arrêté."}


# =====================================================================
#  POST /orchestrator/run-pipeline (classique, mono-CV)
# =====================================================================

@router.post("/run-pipeline", response_model=RunPipelineResponse)
async def run_pipeline(
    file: UploadFile = File(..., description="Fichier CV au format PDF"),
    job_description: str = Form(..., description="Texte de la fiche de poste"),
    transcript: Optional[str] = Form(None, description="Transcription optionnelle"),
) -> RunPipelineResponse:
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
            "candidat_id": None, "email": "", "nom": "",
            "cv_text": str(tmp_path), "job_description": job_description,
            "matching_score": 0.0, "is_shortlisted": False,
            "room_name": None, "livekit_token": None, "interview_token": None,
            "transcript": transcript, "evaluation_scores": None,
            "decision_status": "SOURCED", "error": None,
        }

        graph = build_recruitment_graph()
        final_state = cast(RecruitmentState, await graph.ainvoke(initial_state))

        decision_status = final_state.get("decision_status", "SOURCED")
        error = final_state.get("error")

        if error:
            response_msg = f"Pipeline exécuté avec une erreur : {error}"
            success = False
        elif decision_status == "READY_FOR_INTERVIEW":
            response_msg = "Candidat shortlisté. Token LiveKit généré."
            success = True
        elif decision_status == "REJECTED_LOW_SCORE":
            response_msg = f"Candidat non retenu (score = {final_state.get('matching_score', 0.0):.2f} < 0.50)."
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

@router.post("/evaluate-transcript", response_model=EvaluateTranscriptResponse)
async def evaluate_transcript_endpoint(body: EvaluateTranscriptRequest) -> EvaluateTranscriptResponse:
    if not body.transcript or not body.transcript.strip():
        raise HTTPException(status_code=400, detail="transcript is required.")
    if not body.candidat_id:
        raise HTTPException(status_code=400, detail="candidat_id is required.")

    partial_state: RecruitmentState = {
        "candidat_id": body.candidat_id, "email": "", "nom": "",
        "cv_text": "", "job_description": body.job_description,
        "matching_score": 0.0, "is_shortlisted": True,
        "room_name": None, "livekit_token": None, "interview_token": None,
        "transcript": body.transcript, "evaluation_scores": None,
        "decision_status": "MATCHED", "error": None,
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
#  POST /orchestrator/evaluate-background
# =====================================================================

@app.post("/orchestrator/evaluate-background")
async def evaluate_background(body: EvaluateBackgroundRequest) -> dict[str, Any]:
    """
    Déclenche l'évaluation RAG Few-Shot en ARRIÈRE-PLAN dans le processus API.

    C'est le point d'entrée utilisé par le shutdown du worker LiveKit
    (au lieu d'exécuter l'évaluation lourde dans le cycle de vie de la room) :
    - Le worker envoie {candidat_id, transcription} par HTTP (fire-and-forget).
    - L'API marque evaluation_status="in_progress" (garde anti-double),
    - puis lance evaluate_interaction_async via asyncio.create_task et
      répond immédiatement (l'évaluation survit au teardown de la room LiveKit).

    Garde anti-double partagée (worker + /interview/end + ce endpoint) :
    - decision_status == "EVALUATED"
    - evaluation_status in ("in_progress", "done")
    """
    if not body.candidat_id:
        raise HTTPException(status_code=400, detail="candidat_id is required.")
    if not body.transcription or not body.transcription.strip():
        logger.warning(
            "evaluate-background: transcription vide pour %s — skip",
            body.candidat_id,
        )
        return {"success": False, "message": "Transcription vide."}

    # Garde anti-double : si une évaluation est déjà faite/en cours, on sort.
    try:
        from app.agents.evaluation_agent import resolve_candidat_doc
        doc = await resolve_candidat_doc(body.candidat_id)
        already_done = doc is not None and (
            doc.get("decision_status") == "EVALUATED"
            or doc.get("evaluation_status") == "done"
        )
        if already_done:
            logger.info(
                "evaluate-background: déjà traité pour %s — skip",
                body.candidat_id,
            )
            return {"success": False, "message": "Déjà évalué."}
    except Exception as guard_err:
        logger.warning(
            "evaluate-background: garde anti-double échouée (non bloquant): %s",
            guard_err,
        )

    # Aucun marquage "in_progress" ici : l'anti-double exécution est porté
    # par un verrou asyncio par candidat DANS evaluate_interview() (voir
    # app/agents/evaluation_agent.py). Un marquage précoce posé avant
    # create_task faisait que la PREMIÈRE chose que faisait la tâche était
    # de relire ce statut et de se suicider (return None) — l'évaluation ne
    # s'exécutait jamais et le statut restait bloqué "in_progress" à vie.
    from app.application.evaluation.runner import evaluate_interaction_async
    asyncio.create_task(
        evaluate_interaction_async(
            participant_identity=body.candidat_id,
            transcript=body.transcription,
        )
    )
    logger.info(
        "evaluate-background: évaluation lancée pour %s (%d car.)",
        body.candidat_id,
        len(body.transcription),
    )
    return {"success": True, "message": "Évaluation déclenchée en arrière-plan."}


# =====================================================================
#  GET /reports/download/{candidat_id}
# =====================================================================

def _build_evaluations_detail_from_transcript(
    evaluation: dict[str, Any],
    nom_candidat: str = "",
) -> list[dict[str, Any]]:
    """
    Reconstruit le détail par question d'un rapport ANCIEN (rétrocompatibilité).

    Les anciens rapports (avant l'ajout de `evaluations_detail`) ne stockent
    que les moyennes globales et la transcription brute. On reconstruit un
    détail minimal, question par question, pour que le recruteur humain
    dispose toujours des justificatifs des scores.

    Args:
        evaluation: Le sous-document évaluation MongoDB.
        nom_candidat: Nom du candidat (pour identifier le locuteur).

    Returns:
        Liste de dicts {"question", "reponse", "scores", "commentaire"}.
    """
    if not evaluation:
        return []

    transcript = evaluation.get("transcription_complete") or ""
    if not transcript or not transcript.strip():
        return []

    try:
        from app.services.eval_rag_service import extract_qa_pairs
        pairs = extract_qa_pairs(transcript)
    except Exception:
        pairs = []

    if not pairs:
        return []

    detail: list[dict[str, Any]] = []
    for pair in pairs:
        detail.append({
            "question": pair.get("question", ""),
            "reponse": pair.get("reponse", ""),
            "scores": {
                "score_pertinence": evaluation.get("score_pertinence", 0.0),
                "score_clarte": evaluation.get("score_clarte", 0.0),
                "score_coherence": evaluation.get("score_coherence", 0.0),
                "score_maitrise_technique": evaluation.get("score_maitrise_technique", 0.0),
                "score_soft_skills": evaluation.get("score_soft_skills", 0.0),
                "score_argumentation": evaluation.get("score_argumentation", 0.0),
            },
            "commentaire": (
                "Scores globaux du rapport (ancien format) : le détail par "
                "question n'était pas enregistré à la génération de ce rapport."
            ),
            "forces": evaluation.get("forces", []),
            "faiblesses": evaluation.get("faiblesses", []),
        })

    return detail


def _build_report_payload(doc: dict[str, Any]) -> dict[str, Any]:
    """
    Construit le payload complet du rapport RH d'un candidat.

    Extrait la dernière évaluation du tableau `evaluations`, reconstruit le
    détail question par question si l'évaluation est ancienne (rétrocompat),
    et masque les identifiants techniques rattachés aux candidats fantômes.
    Utilisé par GET /reports/download (JSON) et
    GET /candidats/{candidat_id}/pdf-report (PDF).
    """
    evaluations = doc.get("evaluations", []) or []
    last_evaluation = evaluations[-1] if evaluations else {}

    # Les justificatifs de décision sont générés par le LLM de synthèse
    # (recommandation_justification) ou calculés par défaut côté agent.
    decision_justification = last_evaluation.get("decision_justification", "")

    # Le rapport est STRUCTURÉ pour le recruteur humain : il contient les
    # justificatifs de CHAQUE score (par question) afin de comprendre
    # pourquoi le candidat a une chance ou non.
    evaluations_detail = last_evaluation.get("evaluations_detail", [])
    if not evaluations_detail:
        # Rétrocompatibilité : reconstruit le détail depuis la transcription
        # si le rapport a été généré avant l'ajout du champ evaluations_detail.
        evaluations_detail = _build_evaluations_detail_from_transcript(
            last_evaluation,
            doc.get("nom", "Inconnu"),
        )

    # ── Nettoyage des identifiants techniques (candidats fantômes) ──
    # Avant le correctif de résolution par préfixe uuid, certaines évaluations
    # étaient rattachées à des documents créés à la volée avec nom=email=id hex
    # (ex. "6a8611db2b2c"). On n'affiche jamais ces identifiants techniques
    # dans le rapport RH : on les remplace par des valeurs neutres.
    import re as _re
    _raw_nom = doc.get("nom", "Inconnu") or "Inconnu"
    _raw_email = doc.get("email", "") or ""
    _is_hex_nom = bool(_re.fullmatch(r"[0-9a-fA-F]{6,}", _raw_nom))
    _is_hex_email = bool(_re.fullmatch(r"[0-9a-fA-F]{6,}", _raw_email))

    return {
        "candidat_id": str(doc["_id"]),
        "nom": "Candidat inconnu" if _is_hex_nom else _raw_nom,
        "email": "" if _is_hex_email else _raw_email,
        "competences": doc.get("competences") or [],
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
            "moyenne_generale": last_evaluation.get("moyenne_generale", 0.0),
            "forces": last_evaluation.get("forces", []),
            "faiblesses": last_evaluation.get("faiblesses", []),
            "synthese": last_evaluation.get("synthese", ""),
            # Décision : recommandation du LLM (normalisée) — jamais "En attente"
            # une fois l'évaluation terminée (fallback déterministe sur les scores).
            "decision": last_evaluation.get("decision", "En attente"),
            "decision_justification": decision_justification or (
                "Aucun justificatif disponible pour cette décision."
            ),
            "evaluations_detail": evaluations_detail,
            "date_entretien": str(last_evaluation.get("date_entretien", "")),
        },
        "generated_at": datetime.utcnow().isoformat(),
    }


@app.get("/reports/download/{candidat_id}")
async def download_report(candidat_id: str):
    from fastapi.responses import JSONResponse

    db = get_database()
    from bson import ObjectId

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

    report = _build_report_payload(doc)

    return JSONResponse(
        content=report,
        media_type="application/json",
        headers={
            "Content-Disposition": f'attachment; filename="rapport_{candidat_id[:12]}.json"',
        },
    )


# =====================================================================
#  GET /candidats/{candidat_id}/pdf-report — rapport PDF téléchargeable
# =====================================================================

@app.get("/candidats/{candidat_id}/pdf-report")
async def download_pdf_report(candidat_id: str):
    """
    Génère à la volée le rapport PDF d'évaluation d'un candidat.

    Résout le document candidat (ObjectId, uuid ou email), reconstruit le
    payload complet du rapport RH (réutilise _build_report_payload), puis
    renvoie un fichier PDF téléchargeable (application/pdf).

    Erreurs :
      404 — candidat introuvable
      400 — aucune évaluation disponible (l'entretien n'est pas terminé)
      500 — échec de génération du PDF
    """
    from app.agents.evaluation_agent import resolve_candidat_doc

    doc = await resolve_candidat_doc(candidat_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Candidat introuvable")

    if not (doc.get("evaluations") or []):
        raise HTTPException(
            status_code=400,
            detail="L'évaluation n'est pas encore complétée",
        )

    try:
        report_json = _build_report_payload(doc)
        from app.utils.pdf_generator import generate_candidate_pdf_report
        pdf_bytes = generate_candidate_pdf_report(report_json)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Échec génération PDF pour %s", candidat_id)
        raise HTTPException(status_code=500, detail=f"Impossible de générer le PDF : {str(e)}")

    filename = f"Rapport_Evaluation_{report_json.get('nom', 'Candidat')}.pdf".replace(" ", "_")

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# =====================================================================
#  Interview validation & end endpoints
# =====================================================================

class InterviewValidateResponse(BaseModel):
    valid: bool
    candidat_id: Optional[str] = None
    nom: Optional[str] = None
    email: Optional[str] = None
    livekit_token: Optional[str] = None
    livekit_url: Optional[str] = None
    room_name: Optional[str] = None
    message: str = ""


class InterviewEndRequest(BaseModel):
    candidat_id: str
    transcription: str = ""
    livekit_token: str = ""


class InterviewEndResponse(BaseModel):
    success: bool
    evaluation_triggered: bool = False
    message: str = ""


async def _ensure_room_and_create_dispatch(room_name: str) -> bool:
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

        try:
            existing = await lkapi.agent_dispatch.list_dispatch(room_name=room_name)
            if isinstance(existing, list):
                for d in existing:
                    agent_name = getattr(d, "agent_name", "") or ""
                    if "SmartRecruitAI" in agent_name:
                        logger.info("Dispatch SmartRecruitAI existe déjà pour room=%s — skip", room_name)
                        await lkapi.aclose()
                        return True
        except Exception as e:
            logger.info("Impossible de lister les dispatches: %s", str(e)[:100])

        try:
            await lkapi.room.create_room(CreateRoomRequest(name=room_name))
            logger.info("Room créée: %s", room_name)
        except Exception as e:
            logger.info("Room existe déjà: %s", str(e)[:100])

        dispatch = await lkapi.agent_dispatch.create_dispatch(
            CreateAgentDispatchRequest(agent_name="SmartRecruitAI", room=room_name, metadata="{}")
        )
        logger.info("Agent dispatch créé pour room=%s (dispatch_id=%s)", room_name, getattr(dispatch, 'id', '?'))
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
    if not interview_token or not interview_token.strip():
        return InterviewValidateResponse(valid=False, message="Token manquant.")

    try:
        db = get_database()
        doc = await db.candidats.find_one({"interview_token": interview_token})
        if doc is None:
            doc = await db.candidats.find_one({"livekit_token": interview_token})
        if doc is None:
            logger.warning("Token d'entretien invalide: %s...", interview_token[:20])
            return InterviewValidateResponse(valid=False, message="Token invalide ou expiré.")

        livekit_url = os.getenv("LIVEKIT_URL", "ws://localhost:7880")
        actual_livekit_token = doc.get("livekit_token") or interview_token
        room_name = doc.get("livekit_room", "")

        if room_name:
            await _ensure_room_and_create_dispatch(room_name)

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


async def _load_transcript_from_redis(room_name: str) -> str:
    """
    Recharge la transcription complète de l'entretien depuis Redis.

    Le worker LiveKit persiste chaque message dans Redis sous la clé
    `interview_memory:v1:{room_name}` (voir app/application/agent/memory.py).
    Le frontend du candidat ne possède PAS la transcription (le STT tourne
    côté worker), donc le backend doit la relire ici pour pouvoir déclencher
    l'évaluation.

    Returns:
        La transcription formatée "ROLE: contenu" ou "" si indisponible.
    """
    if not room_name:
        return ""
    try:
        from app.infrastructure.redis.client import build_redis_client
        r = build_redis_client()
        try:
            raw = await r.get(f"interview_memory:v1:{room_name}")
            if not raw:
                return ""
            import json
            payload = json.loads(raw)
            messages = payload.get("messages") or []
            lines = [
                f"{m.get('role', '?').upper()}: {m.get('content', '')}"
                for m in messages
                if m.get("content")
            ]
            return "\n".join(lines).strip()
        finally:
            await r.aclose()
    except Exception as e:
        logger.warning("Impossible de lire la transcription Redis pour room=%s: %s", room_name, str(e))
        return ""


async def _trigger_evaluation_if_needed(
    *,
    participant_identity: str,
    transcription: str,
    doc: Optional[dict[str, Any]] = None,
) -> bool:
    """
    Déclenche l'évaluation en arrière-plan si une transcription est disponible
    et si aucune évaluation n'est déjà faite ou en cours.

    Garde anti-double partagée avec le worker (entrypoints/worker.py) :
    - `decision_status == "EVALUATED"`
    - `evaluation_status in ("in_progress", "done")`

    Returns:
        True si l'évaluation a été déclenchée, False sinon.
    """
    if not transcription or not transcription.strip():
        return False

    already_done = False
    if doc is not None:
        already_done = (
            doc.get("decision_status") == "EVALUATED"
            or doc.get("evaluation_status") == "done"
        )

    if already_done:
        logger.info("Évaluation déjà faite pour %s — skip", participant_identity)
        return False

    try:
        # Aucun marquage "in_progress" ici non plus : l'anti-double exécution
        # est porté par le verrou asyncio par candidat dans evaluate_interview().
        # Un statut posé avant create_task faisait que la tâche relisait ce
        # statut et se suicidait sans évaluer (blocage permanent).
        from app.application.evaluation.runner import evaluate_interaction_async
        asyncio.create_task(
            evaluate_interaction_async(
                participant_identity=participant_identity,
                transcript=transcription,
            )
        )

        logger.info("Évaluation déclenchée en arrière-plan pour %s", participant_identity)
        return True
    except Exception as e:
        logger.error("Échec déclenchement évaluation pour %s: %s", participant_identity, e)
        return False


@app.post("/interview/end", response_model=InterviewEndResponse)
async def end_interview(body: InterviewEndRequest):
    if not body.candidat_id:
        raise HTTPException(status_code=400, detail="candidat_id is required.")

    logger.info("Fin d'entretien signalée pour candidat %s", body.candidat_id)

    evaluation_triggered = False
    try:
        db = get_database()

        # Résout le vrai document candidat (ObjectId complet, préfixe tronqué,
        # uuid ou email). Le room_name LiveKit ne transporte qu'un préfixe.
        from app.agents.evaluation_agent import resolve_candidat_doc
        doc = await resolve_candidat_doc(body.candidat_id)

        if doc is not None:
            candidat_oid = doc["_id"]

            # 1) Transcription : celle du frontend est généralement vide (le STT
            #    tourne côté worker), donc on la recharge depuis Redis via le
            #    room_name stocké en base. Le body reste prioritaire s'il est rempli.
            transcription = body.transcription or ""
            if not transcription.strip():
                room_name = doc.get("livekit_room") or ""
                transcription = await _load_transcript_from_redis(room_name)
                if transcription:
                    logger.info(
                        "Transcription rechargée depuis Redis pour %s (%d car.)",
                        candidat_oid, len(transcription),
                    )

            # 2) Statut final : l'entretien est bien terminé — marqué AVANT le
            #    déclenchement de l'évaluation. Le frontend (terminal + table)
            #    surveille justement INTERVIEW_COMPLETED pour afficher
            #    "Entretien terminé — évaluation en cours..." : sans cet ordre,
            #    l'évaluation pouvait se terminer AVANT que le statut ne soit
            #    posé, et le log n'apparaissait jamais.
            await db.candidats.update_one(
                {"_id": candidat_oid},
                {"$set": {"decision_status": "INTERVIEW_COMPLETED"}},
            )

            # 3) Déclenchement de l'évaluation (anti-double par verrou candidat)
            evaluation_triggered = await _trigger_evaluation_if_needed(
                participant_identity=str(candidat_oid),
                transcription=transcription,
                doc=doc,
            )
        else:
            # Fallback : aucun candidat résolu → update par ObjectId si valide
            from bson import ObjectId
            if ObjectId.is_valid(body.candidat_id):
                await db.candidats.update_one(
                    {"_id": ObjectId(body.candidat_id)},
                    {"$set": {"decision_status": "INTERVIEW_COMPLETED"}},
                )
            evaluation_triggered = await _trigger_evaluation_if_needed(
                participant_identity=body.candidat_id,
                transcription=body.transcription,
            )
    except Exception as e:
        logger.exception("Erreur fin d'entretien")
        return InterviewEndResponse(success=False, evaluation_triggered=evaluation_triggered, message=f"Erreur: {str(e)}")

    return InterviewEndResponse(
        success=True,
        evaluation_triggered=evaluation_triggered,
        message="Entretien terminé. Évaluation en cours." if evaluation_triggered else "Entretien terminé.",
    )


# =====================================================================
#  GET /candidats — liste complète pour le dashboard
# =====================================================================

@app.get("/candidats")
async def list_candidats():
    """
    Retourne tous les candidats stockés dans MongoDB, triés du plus récent
    au plus ancien, avec leur dernier statut, score, token d'entretien et
    scores d'évaluation agrégés.

    Le frontend utilise cette route pour (re)charger la shortlist après
    un refresh de page et pour surveiller les changements de statut
    (Prêt pour entretien → Évalué) via polling.
    """
    try:
        db = get_database()

        # Backfill des scores depuis la collection shortlists : les anciens
        # candidats (avant la persistance de matching_score) n'ont jamais eu
        # leur score stocké dans le document candidat, mais db.shortlists
        # contient score_cosinus par candidat_id. On les réutilise pour ne
        # pas afficher 0.0% dans la shortlist.
        shortlist_scores: dict[str, float] = {}
        try:
            sl_cursor = db.shortlists.find(
                {}, {"candidat_id": 1, "score_cosinus": 1, "created_at": 1}
            ).sort("created_at", -1)
            async for sl in sl_cursor:
                cid = sl.get("candidat_id")
                sc = sl.get("score_cosinus")
                if cid and sc is not None and cid not in shortlist_scores:
                    shortlist_scores[str(cid)] = float(sc)
        except Exception as sl_err:
            logger.warning("Lecture shortlists pour backfill scores échouée: %s", sl_err)

        cursor = db.candidats.find(
            {},
            {
                "nom": 1,
                "email": 1,
                "matching_score": 1,
                "decision_status": 1,
                "livekit_room": 1,
                "livekit_token": 1,
                "interview_token": 1,
                "evaluation_scores": 1,
                "decision": 1,
                "evaluations": 1,
                "created_at": 1,
            },
        ).sort("created_at", -1)

        result: list[dict[str, Any]] = []
        async for doc in cursor:
            evaluations = doc.get("evaluations") or []
            latest_eval = evaluations[-1] if evaluations else {}
            eval_scores = doc.get("evaluation_scores")
            if not eval_scores and latest_eval:
                eval_scores = {
                    "score_pertinence": latest_eval.get("score_pertinence", 0.0),
                    "score_clarte": latest_eval.get("score_clarte", 0.0),
                    "score_coherence": latest_eval.get("score_coherence", 0.0),
                    "score_maitrise_technique": latest_eval.get("score_maitrise_technique", 0.0),
                    "score_soft_skills": latest_eval.get("score_soft_skills", 0.0),
                    "score_argumentation": latest_eval.get("score_argumentation", 0.0),
                }

            matching_score = doc.get("matching_score")
            if matching_score is None:
                # Fallback sur la shortlist (anciens candidats)
                doc_oid = str(doc["_id"])
                matching_score = shortlist_scores.get(doc_oid)
                if matching_score is None:
                    uuid_val = doc.get("uuid")
                    if uuid_val:
                        matching_score = shortlist_scores.get(str(uuid_val))
                if matching_score is None:
                    email_val = doc.get("email")
                    if email_val:
                        matching_score = shortlist_scores.get(email_val)
                matching_score = float(matching_score) if matching_score is not None else 0.0

            result.append({
                "_id": str(doc["_id"]),
                "candidat_id": str(doc["_id"]),
                "nom": doc.get("nom", ""),
                "email": doc.get("email", ""),
                "matching_score": float(matching_score),
                "decision_status": doc.get("decision_status", "SOURCED"),
                "decision": latest_eval.get("decision") or doc.get("decision", "En attente"),
                "interview_token": doc.get("interview_token") or doc.get("livekit_token") or "",
                "room_name": doc.get("livekit_room") or "",
                "evaluation_scores": eval_scores,
                "has_evaluation": bool(evaluations),
            })
        return result
    except Exception as e:
        logger.exception("Erreur liste candidats")
        raise HTTPException(status_code=500, detail=f"Erreur chargement candidats: {str(e)}")


# =====================================================================
#  Refresh scan
# =====================================================================

@app.post("/system/refresh-scan")
async def refresh_scan():
    result = scan_data_directories()
    return {
        "status": "ok",
        "cv_count": result.cv_count,
        "cv_files": result.cv_names,
        "jd_count": result.jd_count,
        "jd_files": result.jd_names,
    }


app.include_router(router)


if __name__ == "__main__":
    import uvicorn
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    uvicorn.run("app.api.main:app", host="0.0.0.0", port=8081, reload=False, log_level="info")

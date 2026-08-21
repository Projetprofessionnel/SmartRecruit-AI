"""
Routeurs REST du pipeline d'orchestration LangGraph.

Extrait de ``app/api/main.py`` : le routeur préfixé ``/orchestrator`` couvre
l'exécution du pipeline batch SSE, l'arrêt d'urgence, le pipeline mono-CV
classique et les déclenchements d'évaluation (synchrone et arrière-plan).
Les comportements HTTP sont strictement identiques à l'implémentation
historique monolithique.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, Optional, cast

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from app.agents.matching_agent import SHORTLIST_THRESHOLD, MatchedCV, match_job_description
from app.agents.sourcing_agent import extract_text_from_pdf
from app.api.models import (
    EvaluateBackgroundRequest,
    EvaluateTranscriptRequest,
    EvaluateTranscriptResponse,
    RunPipelineResponse,
)
from app.api.state import (
    is_pipeline_interrupted_sync,
    mark_pipeline_end,
    mark_pipeline_start,
    set_pipeline_interrupted,
)
from app.config.auto_scan import get_last_scan
from app.config.database import get_database
from app.orchestration.graph import (
    build_recruitment_graph,
    node_evaluation,
    node_prepare_interview,
    node_sourcing,
)
from app.orchestration.state import RecruitmentState

logger = logging.getLogger("smartrecrut-api")

router = APIRouter(prefix="/orchestrator", tags=["orchestrator"])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

async def _persist_job_description(db, jd_path: Path, job_description: str) -> None:
    """Persiste la fiche de poste dans MongoDB si elle n'existe pas encore."""
    from datetime import datetime

    try:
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


# ---------------------------------------------------------------------------
# POST /orchestrator/run-stream (SSE) — PIPELINE BATCH
# ---------------------------------------------------------------------------

@router.post("/run-stream")
async def run_pipeline_stream():
    """
    Pipeline BATCH via SSE.

    Phase 1 — SOURCING : chaque CV → extraction PDF → MongoDB → ChromaDB.
    Phase 2 — MATCHING GLOBAL : un seul appel match_job_description.
    Phase 3 — SHORTLIST : préparation LiveKit des candidats retenus.
    """
    set_pipeline_interrupted(False)

    scan = get_last_scan()
    if not scan or scan.cv_count == 0:
        raise HTTPException(status_code=400, detail="Aucun CV trouvé dans data/cvs/.")
    if scan.jd_count == 0:
        raise HTTPException(status_code=400, detail="Aucune fiche de poste dans data/job_description/.")

    # Marque le pipeline batch comme actif immédiatement : GET /system/status
    # (polling 5s) reflète ainsi l'état "en cours" pendant toute la phase
    # sourcing/matching, et le bouton du frontend reste désactivé.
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

    # Persiste la fiche de poste dans MongoDB.
    await _persist_job_description(get_database(), jd_path, job_description)

    cv_count = len(scan.cv_files)

    async def _run_batch() -> AsyncGenerator[str, None]:
        yield f"event: start\ndata: {json.dumps({'total_cvs': cv_count, 'cv_files': scan.cv_names, 'job_description': jd_path.name})}\n\n"

        # ── Phase 1 — SOURCING : chaque CV → MongoDB + ChromaDB ──
        sourced_candidates: list[dict[str, Any]] = []

        for idx, cv_path in enumerate(scan.cv_files):
            if is_pipeline_interrupted_sync():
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

                yield (
                    "event: node_sourcing\n"
                    f"data: {json.dumps({'status': 'completed', 'candidat_id': cid, 'nom': state_after.get('nom'), 'email': state_after.get('email'), 'cv': cv_name, 'index': idx + 1, 'total': cv_count})}\n\n"
                )

            except Exception as e:
                logger.exception("Erreur sourcing %s", cv_name)
                yield f"event: node_sourcing\ndata: {json.dumps({'status': 'error', 'cv': cv_name, 'error': str(e)})}\n\n"

        if is_pipeline_interrupted_sync():
            return

        # ── Phase 2 — MATCHING GLOBAL : une seule requête ChromaDB ──
        yield f"event: node_matching\ndata: {json.dumps({'status': 'running', 'phase': 'matching_global', 'total': len(sourced_candidates)})}\n\n"

        try:
            matches: list[MatchedCV] = await match_job_description(
                jd_text=job_description,
                top_k=max(cv_count, len(sourced_candidates)),
                client=None,
                jd_competences=None,
            )

            # Index candidat_id → sourced ; évite l'écrasement des doublons email.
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

                # Persiste le matching_score : le frontend recharge la shortlist
                # via GET /candidats, sans cette écriture le score serait perdu.
                try:
                    from bson import ObjectId

                    db = get_database()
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

                yield (
                    "event: node_matching\n"
                    f"data: {json.dumps({'candidat_id': cid, 'nom': sourced.get('nom', '?'), 'email': sourced.get('email', '?'), 'cv': sourced.get('cv_name', '?'), 'status': 'shortlisted' if is_shortlisted else 'rejected', 'matching_score': m.score_cosinus, 'score_vectoriel': m.score_vectoriel, 'score_skills': m.score_skills, 'is_shortlisted': is_shortlisted})}\n\n"
                )

        except Exception as e:
            logger.exception("Erreur matching global")
            yield f"event: node_matching\ndata: {json.dumps({'status': 'error', 'error': str(e)})}\n\n"
            return

        # ── Phase 3 — SHORTLIST + LiveKit pour les retenus ──
        shortlisted = [m for m in matches if m.score_cosinus >= SHORTLIST_THRESHOLD]

        for m in shortlisted:
            if is_pipeline_interrupted_sync():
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

                yield (
                    "event: node_prepare_interview\n"
                    f"data: {json.dumps({'status': 'completed', 'candidat_id': m.candidat_id, 'nom': m.nom or '', 'room_name': state_ready.get('room_name'), 'livekit_token': state_ready.get('livekit_token'), 'interview_token': state_ready.get('livekit_token') or ''})}\n\n"
                )

            except Exception as e:
                logger.exception("Erreur préparation interview pour %s", m.candidat_id)
                yield f"event: node_prepare_interview\ndata: {json.dumps({'status': 'error', 'candidat_id': m.candidat_id, 'error': str(e)})}\n\n"

        # ── Event awaiting_interviews ─────────────────────────────
        # Le pipeline batch est terminé, mais le pipeline GLOBAL reste actif
        # tant que les candidats shortlistés n'ont pas passé leur entretien.
        if shortlisted:
            message_awaiting = "Candidats shortlistés. En attente de leur entretien avec l'agent recruteur."
            yield f"event: awaiting_interviews\ndata: {json.dumps({'status': 'awaiting', 'total_shortlisted': len(shortlisted), 'message': message_awaiting})}\n\n"

        # Event final
        yield f"event: complete\ndata: {json.dumps({'status': 'completed', 'total_sourced': len(sourced_candidates), 'total_shortlisted': len(shortlisted), 'shortlisted_ids': [m.candidat_id for m in shortlisted]})}\n\n"

    async def event_generator() -> AsyncGenerator[str, None]:
        """
        Enveloppe du flux SSE : garantit la libération du marqueur "batch"
        sur tous les chemins de sortie (fin normale, interruption, erreur,
        fermeture par le client → GeneratorExit).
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


# ---------------------------------------------------------------------------
# POST /orchestrator/interrupt
# ---------------------------------------------------------------------------

@router.post("/interrupt")
async def interrupt_pipeline():
    """Arrête d'urgence le pipeline batch en cours."""
    from app.api.state import interrupt_pipeline as _interrupt

    await _interrupt()
    logger.warning("Pipeline interrompu par l'utilisateur.")
    return {"status": "interrupted", "message": "Le pipeline a été arrêté."}


# ---------------------------------------------------------------------------
# POST /orchestrator/run-pipeline (classique, mono-CV)
# ---------------------------------------------------------------------------

@router.post("/run-pipeline", response_model=RunPipelineResponse)
async def run_pipeline(
    file: UploadFile = File(..., description="Fichier CV au format PDF"),
    job_description: str = Form(..., description="Texte de la fiche de poste"),
    transcript: Optional[str] = Form(None, description="Transcription optionnelle"),
) -> RunPipelineResponse:
    """Exécute le pipeline complet LangGraph pour un CV unique."""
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


# ---------------------------------------------------------------------------
# POST /orchestrator/evaluate-transcript
# ---------------------------------------------------------------------------

@router.post("/evaluate-transcript", response_model=EvaluateTranscriptResponse)
async def evaluate_transcript_endpoint(body: EvaluateTranscriptRequest) -> EvaluateTranscriptResponse:
    """Évalue une transcription via le nœud d'évaluation RAG Few-Shot."""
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


# ---------------------------------------------------------------------------
# POST /orchestrator/evaluate-background
# ---------------------------------------------------------------------------

@router.post("/evaluate-background")
async def evaluate_background(body: EvaluateBackgroundRequest) -> dict[str, Any]:
    """
    Déclenche l'évaluation RAG Few-Shot en arrière-plan.

    Point d'entrée utilisé par le shutdown du worker LiveKit (fire-and-forget) :
    l'API lance ``evaluate_interaction_async`` via asyncio.create_task et répond
    immédiatement ; l'évaluation survit au teardown de la room LiveKit.

    Garde anti-double partagée : décision EVALUATED ou evaluation_status
    "done"/"in_progress" → on ne relance pas.
    """
    if not body.candidat_id:
        raise HTTPException(status_code=400, detail="candidat_id is required.")
    if not body.transcription or not body.transcription.strip():
        logger.warning("evaluate-background: transcription vide pour %s — skip", body.candidat_id)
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
            logger.info("evaluate-background: déjà traité pour %s — skip", body.candidat_id)
            return {"success": False, "message": "Déjà évalué."}
    except Exception as guard_err:
        logger.warning("evaluate-background: garde anti-double échouée (non bloquant): %s", guard_err)

    # L'anti-double exécution est porté par un verrou asyncio par candidat dans
    # evaluate_interview() ; on ne pose AUCUN statut "in_progress" avant la tâche.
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

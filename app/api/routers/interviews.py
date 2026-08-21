"""
Routeurs REST des entretiens (validation du token et fin d'entretien).

Extrait de ``app/api/main.py`` : la préparation de la room LiveKit (dispatch
agent), le rechargement de la transcription Redis et le déclenchement de
l'évaluation sont isolés dans ce module pour rester testables.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Any, Optional

from fastapi import APIRouter, HTTPException

from app.api.models import (
    InterviewEndRequest,
    InterviewEndResponse,
    InterviewValidateResponse,
)

logger = logging.getLogger("smartrecrut-api")

router = APIRouter(tags=["interviews"])


# ---------------------------------------------------------------------------
# Helpers LiveKit
# ---------------------------------------------------------------------------

async def _ensure_room_and_create_dispatch(room_name: str) -> bool:
    """Crée la room LiveKit et le dispatch de l'agent SmartRecruitAI."""
    api_key = os.getenv("LIVEKIT_API_KEY")
    api_secret = os.getenv("LIVEKIT_API_SECRET")
    livekit_url = os.getenv("LIVEKIT_URL")

    if not api_key or not api_secret or not livekit_url:
        logger.warning("LiveKit non configuré — impossible de préparer la room")
        return False

    try:
        from livekit.api import LiveKitAPI
        from livekit.protocol.agent_dispatch import CreateAgentDispatchRequest
        from livekit.protocol.room import CreateRoomRequest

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


# ---------------------------------------------------------------------------
# GET /interview/validate/{interview_token}
# ---------------------------------------------------------------------------

@router.get("/interview/validate/{interview_token}", response_model=InterviewValidateResponse)
async def validate_interview_token(interview_token: str):
    """Valide un token d'entretien et prépare la room/dispatch si nécessaire."""
    if not interview_token or not interview_token.strip():
        return InterviewValidateResponse(valid=False, message="Token manquant.")

    try:
        from app.config.database import get_database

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


# ---------------------------------------------------------------------------
# Helpers transcription + déclenchement évaluation
# ---------------------------------------------------------------------------

async def _load_transcript_from_redis(room_name: str) -> str:
    """
    Recharge la transcription complète de l'entretien depuis Redis.

    Le worker LiveKit persiste chaque message sous la clé
    ``interview_memory:v1:{room_name}``. Le frontend du candidat ne possède
    PAS la transcription (le STT tourne côté worker), donc le backend la
    relit ici pour déclencher l'évaluation.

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

    Garde anti-double partagée avec le worker (entrypoints/worker/__main__.py) :
    - ``decision_status == "EVALUATED"``
    - ``evaluation_status in ("in_progress", "done")``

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
        # La concurrence est gérée par le verrou asyncio par candidat dans
        # evaluate_interview() ; aucun statut "in_progress" n'est posé avant.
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


# ---------------------------------------------------------------------------
# POST /interview/end
# ---------------------------------------------------------------------------

@router.post("/interview/end", response_model=InterviewEndResponse)
async def end_interview(body: InterviewEndRequest):
    """Marque la fin d'un entretien et déclenche l'évaluation si possible."""
    if not body.candidat_id:
        raise HTTPException(status_code=400, detail="candidat_id is required.")

    logger.info("Fin d'entretien signalée pour candidat %s", body.candidat_id)

    evaluation_triggered = False
    try:
        from bson import ObjectId

        from app.agents.evaluation_agent import resolve_candidat_doc
        from app.config.database import get_database

        db = get_database()
        doc = await resolve_candidat_doc(body.candidat_id)

        if doc is not None:
            candidat_oid = doc["_id"]

            # 1) Transcription : celle du frontend est généralement vide (STT
            #    côté worker), on la recharge depuis Redis via le room_name.
            transcription = body.transcription or ""
            if not transcription.strip():
                room_name = doc.get("livekit_room") or ""
                transcription = await _load_transcript_from_redis(room_name)
                if transcription:
                    logger.info(
                        "Transcription rechargée depuis Redis pour %s (%d car.)",
                        candidat_oid, len(transcription),
                    )

            # 2) Statut final posé AVANT le déclenchement : le frontend
            #    surveille INTERVIEW_COMPLETED pour afficher
            #    "Entretien terminé — évaluation en cours...".
            await db.candidats.update_one(
                {"_id": candidat_oid},
                {"$set": {"decision_status": "INTERVIEW_COMPLETED"}},
            )

            # 3) Déclenchement de l'évaluation (anti-double par verrou candidat).
            evaluation_triggered = await _trigger_evaluation_if_needed(
                participant_identity=str(candidat_oid),
                transcription=transcription,
                doc=doc,
            )
        else:
            # Fallback : aucun candidat résolu → update par ObjectId si valide.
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

"""
Nœuds de préparation d'entretien et de rejet du pipeline LangGraph.

Extrait de l'ancien ``app/orchestration/nodes.py`` : génération de la salle
LiveKit et du jeton JWT, routage conditionnel et rejet des candidats non
retenus.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any, Dict

from app.orchestration.state import RecruitmentState

logger = logging.getLogger("smartrecrut-orchestrator")


def should_interview(state: RecruitmentState) -> str:
    """
    Routeur conditionnel LangGraph.

    Returns:
        "node_prepare_interview" si shortlisté, sinon "node_reject_candidate".
    """
    if state.get("is_shortlisted", False) and not state.get("error"):
        logger.info("Route → node_prepare_interview (shortlisté)")
        return "node_prepare_interview"
    logger.info("Route → node_reject_candidate (non retenu)")
    return "node_reject_candidate"


async def node_prepare_interview(state: RecruitmentState) -> Dict[str, Any]:
    """
    Génère la salle LiveKit, le jeton JWT et persiste le statut
    READY_FOR_INTERVIEW.

    Écrit dans l'état :
      - room_name, livekit_token, decision_status = "READY_FOR_INTERVIEW"
    """
    logger.info("=== NŒUD PREPARE INTERVIEW ===")

    from app.config.database import get_database
    from app.orchestration.interview import generate_livekit_token, make_room_name

    candidat_id = state.get("candidat_id", "")
    nom = state.get("nom", "Candidat")
    email = state.get("email", "")

    if not candidat_id:
        return {
            **state,
            "room_name": None,
            "livekit_token": None,
            "decision_status": "READY_FOR_INTERVIEW",
            "error": "candidat_id is required to prepare interview.",
        }

    try:
        room_name = make_room_name(candidat_id)
        identity = f"candidat-{candidat_id[:8]}" if candidat_id else f"candidat-{uuid.uuid4().hex[:8]}"
        livekit_token = generate_livekit_token(
            identity=identity,
            room_name=room_name,
            participant_name=nom,
        )

        if candidat_id:
            try:
                from bson import ObjectId
                db = get_database()
                if ObjectId.is_valid(candidat_id):
                    await db.candidats.update_one(
                        {"_id": ObjectId(candidat_id)},
                        {
                            "$set": {
                                "decision_status": "READY_FOR_INTERVIEW",
                                "livekit_room": room_name,
                                "livekit_token": livekit_token or "",
                                "interview_token": livekit_token or "",
                            }
                        },
                    )
            except Exception as e:
                logger.warning("Impossible de persister le statut READY_FOR_INTERVIEW : %s", str(e))

    except Exception as e:
        logger.exception("Erreur lors de la préparation de l'entretien")
        return {
            **state,
            "room_name": None,
            "livekit_token": None,
            "decision_status": "READY_FOR_INTERVIEW",
            "error": f"Interview preparation failed: {str(e)}",
        }

    return {
        **state,
        "room_name": room_name,
        "livekit_token": livekit_token,
        "decision_status": "READY_FOR_INTERVIEW",
        "error": None,
    }


async def node_reject_candidate(state: RecruitmentState) -> Dict[str, Any]:
    """
    Marque le candidat comme non retenu et persiste dans MongoDB.

    Écrit dans l'état :
      - decision_status = "REJECTED_LOW_SCORE"
    """
    logger.info("=== NŒUD REJECT CANDIDATE ===")

    from app.config.database import get_database

    candidat_id = state.get("candidat_id", "")
    matching_score = state.get("matching_score", 0.0)

    if candidat_id:
        try:
            from bson import ObjectId
            db = get_database()
            if ObjectId.is_valid(candidat_id):
                await db.candidats.update_one(
                    {"_id": ObjectId(candidat_id)},
                    {"$set": {"decision_status": "REJECTED_LOW_SCORE", "matching_score": matching_score}},
                )
                logger.info("Candidat %s rejeté (score=%.4f) — statut persisté.", candidat_id, matching_score)
        except Exception as e:
            logger.warning("Impossible de persister le rejet : %s", str(e))

    return {**state, "decision_status": "REJECTED_LOW_SCORE", "error": None}


__all__ = [
    "node_prepare_interview",
    "node_reject_candidate",
    "should_interview",
]

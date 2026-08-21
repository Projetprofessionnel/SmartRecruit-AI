"""
Routeurs REST des candidats pour le dashboard.

Extrait de ``app/api/main.py`` : la liste des candidats recharge la
shortlist, les scores de matching (avec backfill depuis ``shortlists``)
et les scores d'évaluation pour le polling du frontend.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException

logger = logging.getLogger("smartrecrut-api")

router = APIRouter(tags=["candidates"])


async def _load_shortlist_scores(db) -> dict[str, float]:
    """Recharge les scores de matching depuis la collection shortlists."""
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
    return shortlist_scores


@router.get("/candidats")
async def list_candidats():
    """
    Retourne tous les candidats stockés dans MongoDB, triés du plus récent
    au plus ancien, avec statut, score, tokens et scores d'évaluation.

    Le frontend utilise cette route pour (re)charger la shortlist après un
    refresh et surveiller les changements de statut via polling.
    """
    try:
        from app.config.database import get_database

        db = get_database()

        # Backfill des scores depuis la collection shortlists pour les
        # anciens candidats dont matching_score n'était pas persisté.
        shortlist_scores = await _load_shortlist_scores(db)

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

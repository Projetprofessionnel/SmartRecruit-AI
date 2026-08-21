"""
Nœud de matching du pipeline LangGraph.

Extrait de l'ancien ``app/orchestration/nodes.py`` : calcule le score
hybride (direct + ChromaDB) entre le CV du candidat et la fiche de poste.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict

from app.agents.matching_agent import SHORTLIST_THRESHOLD, match_job_description
from app.orchestration.state import RecruitmentState

logger = logging.getLogger("smartrecrut-orchestrator")


async def node_matching(state: RecruitmentState) -> Dict[str, Any]:
    """
    Calcule le score hybride entre le CV du candidat et la fiche de poste.

    Stratégie :
    1. Similarité directe CV ↔ JD (toujours disponible, fiable).
    2. Enrichissement ChromaDB via match_job_description.
    3. Combinaison pondérée (70% direct / 30% ChromaDB) si les deux scores
       sont présents.

    Écrit dans l'état :
      - matching_score, is_shortlisted, decision_status = "MATCHED"
    """
    logger.info("=== NŒUD MATCHING ===")

    from app.config.database import get_database

    cv_text = state.get("cv_text", "")
    job_description = state.get("job_description", "")

    if not cv_text or not job_description:
        return {
            **state,
            "matching_score": 0.0,
            "is_shortlisted": False,
            "decision_status": "MATCHED",
            "error": "cv_text or job_description is empty.",
        }

    score = 0.0

    # Stratégie 1 : similarité directe CV ↔ JD.
    try:
        from app.agents.matching_agent import compute_cosine_similarity
        score = await asyncio.to_thread(compute_cosine_similarity, cv_text, job_description)
        logger.info(
            "Matching direct CV ↔ JD : score=%.4f (len_cv=%d, len_jd=%d)",
            score, len(cv_text), len(job_description),
        )
    except Exception as e:
        logger.warning("Matching direct échoué : %s. Fallback ChromaDB.", str(e))

    # Stratégie 2 : enrichissement ChromaDB.
    try:
        candidates_found = await match_job_description(
            jd_text=job_description,
            top_k=5,
            client=None,
        )
        email = state.get("email", "")
        candidat_id = state.get("candidat_id", "")
        chroma_score = 0.0

        for mc in candidates_found:
            if (mc.email and mc.email == email) or (mc.candidat_id and mc.candidat_id == candidat_id):
                chroma_score = mc.score_cosinus
                break
        else:
            if candidates_found:
                chroma_score = candidates_found[0].score_cosinus

        if score == 0.0 and chroma_score > 0.0:
            score = chroma_score
            logger.info("Matching ChromaDB fallback : score=%.4f", score)
        elif score > 0.0 and chroma_score > 0.0:
            direct_score = score
            score = round(direct_score * 0.7 + chroma_score * 0.3, 4)
            logger.info(
                "Matching combiné (direct %.4f × 0.7 + chroma %.4f × 0.3) = %.4f",
                direct_score, chroma_score, score,
            )
    except Exception as e:
        logger.warning("Matching ChromaDB échoué (non bloquant) : %s", str(e))

    if score == 0.0:
        logger.warning("Aucun score de matching obtenu (direct + ChromaDB)")

    is_shortlisted = score >= SHORTLIST_THRESHOLD
    final_score = round(score, 4)

    candidat_id = state.get("candidat_id", "")
    if candidat_id:
        try:
            from bson import ObjectId
            db = get_database()
            if ObjectId.is_valid(candidat_id):
                await db.candidats.update_one(
                    {"_id": ObjectId(candidat_id)},
                    {"$set": {"matching_score": final_score, "is_shortlisted": is_shortlisted}},
                )
                logger.info("matching_score persisté pour %s : %.4f (shortlisted=%s)", candidat_id, final_score, is_shortlisted)
        except Exception as e:
            logger.warning("Impossible de persister matching_score : %s", str(e))

    return {
        **state,
        "matching_score": final_score,
        "is_shortlisted": is_shortlisted,
        "decision_status": "MATCHED",
        "error": None,
    }


__all__ = ["node_matching"]

"""
Nœud d'évaluation RAG Few-Shot du pipeline LangGraph.

Extrait de l'ancien ``app/orchestration/nodes.py`` : reçoit la transcription,
appelle l'agent d'évaluation RAG Few-Shot et enregistre le rapport final dans
MongoDB.
"""

from __future__ import annotations

import logging
from typing import Any, Dict

from app.orchestration.state import RecruitmentState

logger = logging.getLogger("smartrecrut-orchestrator")


async def node_evaluation(state: RecruitmentState) -> Dict[str, Any]:
    """
    Reçoit la transcription, appelle l'agent d'évaluation RAG Few-Shot et
    enregistre le rapport final dans MongoDB.

    Écrit dans l'état :
      - evaluation_scores, decision_status = "EVALUATED"
    """
    logger.info("=== NŒUD EVALUATION (RAG Few-Shot) ===")

    transcript = state.get("transcript")
    email = state.get("email", "")

    if not transcript or not transcript.strip():
        return {
            **state,
            "evaluation_scores": None,
            "decision_status": "EVALUATED",
            "error": "No transcript provided for evaluation.",
        }

    participant_identity = email or "candidat-inconnu"

    try:
        from app.agents.evaluation_agent import evaluate_interview

        eval_id = await evaluate_interview(
            transcript=transcript,
            participant_identity=participant_identity,
        )

        if eval_id is None:
            logger.warning("L'évaluation RAG Few-Shot n'a pas produit d'ID.")
            return {
                **state,
                "evaluation_scores": {
                    "score_pertinence": 5.0,
                    "score_clarte": 5.0,
                    "score_coherence": 5.0,
                    "score_maitrise_technique": 5.0,
                    "score_soft_skills": 5.0,
                    "score_argumentation": 5.0,
                },
                "decision_status": "EVALUATED",
                "error": "Evaluation RAG returned None",
            }

        # Lit l'évaluation depuis MongoDB pour l'avoir dans le state.
        try:
            from app.config.database import get_database

            db = get_database()
            candidat = await db.candidats.find_one({"email": participant_identity})
            if candidat and candidat.get("evaluations"):
                latest_eval = candidat["evaluations"][-1]
                scores = {
                    "score_pertinence": float(latest_eval.get("score_pertinence", 5.0)),
                    "score_clarte": float(latest_eval.get("score_clarte", 5.0)),
                    "score_coherence": float(latest_eval.get("score_coherence", 5.0)),
                    "score_maitrise_technique": float(latest_eval.get("score_maitrise_technique", 5.0)),
                    "score_soft_skills": float(latest_eval.get("score_soft_skills", 5.0)),
                    "score_argumentation": float(latest_eval.get("score_argumentation", 5.0)),
                }
                logger.info(
                    "Évaluation RAG Few-Shot terminée. Scores: p=%.1f c=%.1f co=%.1f mt=%.1f ss=%.1f a=%.1f",
                    scores["score_pertinence"], scores["score_clarte"],
                    scores["score_coherence"], scores["score_maitrise_technique"],
                    scores["score_soft_skills"], scores["score_argumentation"],
                )
                return {**state, "evaluation_scores": scores, "decision_status": "EVALUATED", "error": None}
        except Exception as read_err:
            logger.warning("Impossible de lire l'évaluation depuis MongoDB: %s", str(read_err))

    except Exception as e:
        logger.exception("Erreur lors de l'évaluation RAG Few-Shot")
        return {
            **state,
            "evaluation_scores": None,
            "decision_status": "EVALUATED",
            "error": f"Evaluation RAG failed: {str(e)}",
        }

    return {**state, "evaluation_scores": None, "decision_status": "EVALUATED", "error": None}


__all__ = ["node_evaluation"]

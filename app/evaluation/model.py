"""
Évaluateur NLP/ML des transcriptions d'entretien.

Extrait de l'ancien ``app/evaluation/nlp_evaluator.py`` : inférence asynchrone et
singleton global. Le chargement du modèle est délégué à ``app.evaluation.model_loader``
et le fallback heuristique à ``app.evaluation.heuristics``.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Optional

from app.evaluation.heuristics import heuristic_evaluate
from app.evaluation.model_loader import load_model_from_disk
from app.evaluation.types import EvaluationScores

logger = logging.getLogger("smartrecrut-ai-agent")

# Durée moyenne minimale d'entretien (seuil heuristique) — constante extraite
# pour éviter les magic numbers dans l'inférence ML.
_AVG_SCORE_RETENU: float = 7.0


class CustomMLEvaluator:
    """Évaluateur NLP/ML pour les transcriptions d'entretien.

    Comportement : si evaluator_model.pkl est présent → inférence via le modèle
    entraîné, sinon → fallback heuristique (scores neutres + extraction basique).
    """

    def __init__(self) -> None:
        loaded = load_model_from_disk()
        self._model: Any = loaded.model
        self._vectorizer: Any = loaded.vectorizer
        self._model_loaded: bool = loaded.is_loaded

    async def evaluate_transcript(self, transcript: str) -> dict[str, Any]:
        """Évalue une transcription, via ML si le modèle est chargé, sinon fallback."""
        if not transcript or not transcript.strip():
            return EvaluationScores(
                score_pertinence=0.0,
                score_clarte=0.0,
                score_coherence=0.0,
                score_maitrise_technique=0.0,
                score_soft_skills=0.0,
                score_argumentation=0.0,
                forces=[],
                faiblesses=["Transcription vide."],
                synthese="Aucune transcription disponible pour évaluation.",
            ).to_dict()

        if self._model_loaded and self._model is not None:
            try:
                return await self._model_inference(transcript)
            except Exception as e:
                logger.error("Inférence ML échouée : %s. Bascule sur le fallback heuristique.", str(e))

        return heuristic_evaluate(transcript).to_dict()

    async def _model_inference(self, transcript: str) -> dict[str, Any]:
        """Exécute l'inférence via le modèle ML chargé (dans un thread séparé)."""
        loop = asyncio.get_running_loop()

        def _predict() -> list[float]:
            if self._vectorizer is not None:
                features = self._vectorizer.transform([transcript])
                raw_scores = self._model.predict(features)
            else:
                raw_scores = self._model.predict([transcript])

            if hasattr(raw_scores, "tolist"):
                scores_list = raw_scores.tolist()
            else:
                scores_list = list(raw_scores)

            if scores_list and isinstance(scores_list[0], list):
                scores_list = scores_list[0]

            while len(scores_list) < 6:
                scores_list.append(5.0)
            scores_list = scores_list[:6]

            return [float(s) for s in scores_list]

        scores = await loop.run_in_executor(None, _predict)

        heuristic = heuristic_evaluate(transcript)
        avg = sum(scores) / 6
        if avg >= 7:
            synthese = (
                f"Profil évalué favorablement par le modèle (moyenne {avg:.1f}/10). "
                "Le candidat démontre de bonnes compétences globales."
            )
        elif avg >= 5:
            synthese = (
                f"Profil dans la moyenne (moyenne {avg:.1f}/10). "
                "Entretien satisfaisant sans point fort marquant."
            )
        else:
            synthese = (
                f"Profil en dessous de la moyenne (moyenne {avg:.1f}/10). "
                "Des axes d'amélioration sont à prévoir."
            )

        return {
            "score_pertinence": scores[0],
            "score_clarte": scores[1],
            "score_coherence": scores[2],
            "score_maitrise_technique": scores[3],
            "score_soft_skills": scores[4],
            "score_argumentation": scores[5],
            "forces": heuristic.forces,
            "faiblesses": heuristic.faiblesses,
            "synthese": synthese,
        }

    @property
    def is_model_loaded(self) -> bool:
        """True si le modèle ML est chargé et prêt, False si fallback heuristique."""
        return self._model_loaded


_evaluator_instance: Optional[CustomMLEvaluator] = None


def get_evaluator() -> CustomMLEvaluator:
    """Retourne l'instance unique de CustomMLEvaluator (singleton lazy)."""
    global _evaluator_instance
    if _evaluator_instance is None:
        _evaluator_instance = CustomMLEvaluator()
    return _evaluator_instance


def preload_evaluator() -> CustomMLEvaluator:
    """Précharge l'évaluateur NLP/ML (appelable depuis le prewarm du worker)."""
    return get_evaluator()


__all__ = ["CustomMLEvaluator", "get_evaluator", "preload_evaluator"]

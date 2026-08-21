"""
Types de l'évaluation NLP/ML du candidat.

Extraits de l'ancien ``app/evaluation/nlp_evaluator.py`` : la dataclass
``EvaluationScores`` portant les 6 dimensions évaluées, leurs forces,
faiblesses et synthèse, ainsi que le chemin du modèle ``.pkl``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_SAVED_MODELS_DIR = Path(__file__).resolve().parent.parent / "models" / "saved_models"
_MODEL_FILENAME = "evaluator_model.pkl"
MODEL_PATH = _SAVED_MODELS_DIR / _MODEL_FILENAME


@dataclass(frozen=True)
class EvaluationScores:
    """Les 6 scores calculés par le modèle NLP/ML (ou le fallback)."""

    score_pertinence: float = 5.0
    score_clarte: float = 5.0
    score_coherence: float = 5.0
    score_maitrise_technique: float = 5.0
    score_soft_skills: float = 5.0
    score_argumentation: float = 5.0

    forces: list[str] = field(default_factory=list)
    faiblesses: list[str] = field(default_factory=list)
    synthese: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "score_pertinence": self.score_pertinence,
            "score_clarte": self.score_clarte,
            "score_coherence": self.score_coherence,
            "score_maitrise_technique": self.score_maitrise_technique,
            "score_soft_skills": self.score_soft_skills,
            "score_argumentation": self.score_argumentation,
            "forces": self.forces,
            "faiblesses": self.faiblesses,
            "synthese": self.synthese,
        }


__all__ = [
    "EvaluationScores",
    "MODEL_PATH",
]

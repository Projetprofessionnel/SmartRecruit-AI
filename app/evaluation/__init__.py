"""
Paquet d'évaluation NLP/ML du candidat — inférence et scoring automatique.

La logique de l'ancien ``app/evaluation/nlp_evaluator.py`` a été réorganisée
par responsabilité :

- ``types.py``       → EvaluationScores et chemin du modèle .pkl
- ``transcript.py``  → segmentation des tours de parole (agent/candidat)
- ``heuristics.py``  → fallback heuristique (score + forces/faiblesses)
- ``model.py``       → CustomMLEvaluator, singleton et inférence ML

Le module canonique ``app.evaluation.nlp_evaluator`` réexporte ces symboles
pour conserver une compatibilité totale avec les imports existants.
"""

from __future__ import annotations

from app.evaluation.model import (
    CustomMLEvaluator,
    get_evaluator,
    preload_evaluator,
)
from app.evaluation.types import EvaluationScores

__all__ = [
    "CustomMLEvaluator",
    "EvaluationScores",
    "get_evaluator",
    "preload_evaluator",
]

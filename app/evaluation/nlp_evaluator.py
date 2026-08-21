"""
Module canonique de l'évaluation NLP/ML des entretiens candidats.

Point d'entrée historique du paquet ``app.evaluation``. Le contenu
fonctionnel a été réorganisé par responsabilité :

- ``types.py``       → EvaluationScores et chemin du modèle .pkl
- ``transcript.py``  → segmentation des tours de parole (agent/candidat)
- ``heuristics.py``  → fallback heuristique (score + forces/faiblesses)
- ``model.py``       → CustomMLEvaluator, singleton et inférence ML

Ce module réexporte les symboles publics (et les helpers utilisés par les
tests) pour conserver une compatibilité totale avec les imports existants
(``app.evaluation.nlp_evaluator``).
"""

from __future__ import annotations

from app.evaluation.heuristics import (
    _ARGUMENTATION_KEYWORDS,
    _SOFTSKILL_KEYWORDS,
    _TECH_KEYWORDS,
    _WEAKNESS_INDICATORS,
    count_keyword_matches as _count_keyword_matches,
    heuristic_evaluate as _heuristic_evaluate,
)
from app.evaluation.model import (
    CustomMLEvaluator,
    get_evaluator,
    preload_evaluator,
)
from app.evaluation.transcript import (
    _AGENT_PATTERNS,
    _AGENT_RE,
    _CANDIDAT_PATTERNS,
    _CANDIDAT_RE,
    avg_sentence_len as _avg_sentence_len,
    clamp_score as _clamp_score,
    split_transcript as _split_transcript,
)
from app.evaluation.types import EvaluationScores, MODEL_PATH

__all__ = [
    "CustomMLEvaluator",
    "EvaluationScores",
    "MODEL_PATH",
    "_AGENT_PATTERNS",
    "_AGENT_RE",
    "_ARGUMENTATION_KEYWORDS",
    "_CANDIDAT_PATTERNS",
    "_CANDIDAT_RE",
    "_SOFTSKILL_KEYWORDS",
    "_TECH_KEYWORDS",
    "_WEAKNESS_INDICATORS",
    "_avg_sentence_len",
    "_clamp_score",
    "_count_keyword_matches",
    "_heuristic_evaluate",
    "_split_transcript",
    "get_evaluator",
    "preload_evaluator",
]

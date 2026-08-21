"""
Module canonique des prompts et de l'orchestration LLM de l'évaluation RAG Few-Shot.

Point d'entrée historique du paquet ``app.agents.evaluation``. Le contenu a été
réorganisé par responsabilité :

- ``prompters.py``  → prompts système et montage du prompt utilisateur Few-Shot
- ``llm_eval.py``   → appel LLM (Q/R, synthèse) et parsing JSON

Ce module réexporte les symboles publics pour conserver une compatibilité
totale avec les imports existants (``app.agents.evaluation.prompts``).
"""

from __future__ import annotations

from app.agents.evaluation.llm_eval import (
    _extract_score,
    evaluate_single_qa,
    extract_json_object,
    generate_synthese,
)
from app.agents.evaluation.prompters import (
    SYNTHESE_PROMPT,
    SYSTEM_PROMPT,
    build_evaluation_prompt,
)
from app.infrastructure.providers.gemini_llm import build_evaluation_llm

# Alias privés rétrocompatibles (API historique de prompts.py, utilisée par les tests).
_extract_json_object = extract_json_object
_build_evaluation_prompt = build_evaluation_prompt

__all__ = [
    "SYNTHESE_PROMPT",
    "SYSTEM_PROMPT",
    "_build_evaluation_prompt",
    "_extract_json_object",
    "_extract_score",
    "build_evaluation_llm",
    "build_evaluation_prompt",
    "evaluate_single_qa",
    "extract_json_object",
    "generate_synthese",
]

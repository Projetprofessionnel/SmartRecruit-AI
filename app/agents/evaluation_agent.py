"""
Module canonique d'évaluation RAG Few-Shot des entretiens candidats.

Point d'entrée historique du paquet ``app.agents.evaluation``. Le contenu
fonctionnel a été réorganisé par responsabilité :

- ``candidat_resolution``    → résolution des identifiants candidat
- ``types``                  → QuestionEvaluation, EvaluationReport
- ``prompts``                → prompts système et parsing JSON LLM
- ``service``                → flux complet (verrou, évaluation, persistance)

Ce module réexporte les symboles publics pour conserver une compatibilité
totale avec les imports existants (``app.agents.evaluation_agent``).
"""

from __future__ import annotations

from app.agents.evaluation.candidat_resolution import resolve_candidat_doc
from app.agents.evaluation.prompts import (
    SYNTHESE_PROMPT,
    SYSTEM_PROMPT,
    evaluate_single_qa,
    generate_synthese,
)
from app.agents.evaluation.service import (
    evaluate_interview,
    evaluate_interview_background,
)
from app.agents.evaluation.types import (
    EvaluationReport,
    QuestionEvaluation,
)
from app.services.eval_rag_service import TOP_K as _TOP_K

# Nombre de cas étalonnés par question (via eval_rag_service.TOP_K).
RAG_TOP_K: int = _TOP_K

__all__ = [
    "EvaluationReport",
    "QuestionEvaluation",
    "RAG_TOP_K",
    "SYNTHESE_PROMPT",
    "SYSTEM_PROMPT",
    "evaluate_interview",
    "evaluate_interview_background",
    "evaluate_single_qa",
    "generate_synthese",
    "resolve_candidat_doc",
]

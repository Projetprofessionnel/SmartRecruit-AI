"""Paquet d'évaluation RAG Few-Shot des entretiens candidats."""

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

__all__ = [
    "EvaluationReport",
    "QuestionEvaluation",
    "SYNTHESE_PROMPT",
    "SYSTEM_PROMPT",
    "evaluate_interview",
    "evaluate_interview_background",
    "evaluate_single_qa",
    "generate_synthese",
    "resolve_candidat_doc",
]

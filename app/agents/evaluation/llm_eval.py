"""
Orchestration LLM de l'évaluation RAG Few-Shot.

Extraits de l'ancien ``app.agents.evaluation/prompts.py`` : l'appel au LLM
(Q/R, synthèse globale) et le parsing JSON des réponses sont isolés ici.
Les prompts systèmes et le montage utilisateur vivent dans
``app.agents.evaluation.prompters``.

La fabrique LLM est résolue DYNAMIQUEMENT via le module canonique
``app.agents.evaluation.prompts`` au moment de l'appel : les tests
patchent ``prompts.build_evaluation_llm`` (monkeypatch), ce qui n'aurait
aucun effet si la fabrique était importée statiquement ici.
"""

from __future__ import annotations

import json
import logging
import sys
from typing import Any, Callable, Optional

from app.agents.evaluation.prompters import SYNTHESE_PROMPT, SYSTEM_PROMPT, build_evaluation_prompt
from app.agents.evaluation.types import QuestionEvaluation

logger = logging.getLogger("smartrecrut-ai-agent")


def _resolve_llm_factory() -> Callable[[], Any]:
    """
    Retourne la fabrique LLM d'évaluation (résolution dynamique).

    Priorité à ``app.agents.evaluation.prompts.build_evaluation_llm``
    (module canonique, point de monkeypatch des tests) ; fallback sur
    ``gemini_llm.build_evaluation_llm`` si le module canonique n'est pas
    encore chargé (cycle d'import au démarrage).
    """
    prompts_mod = sys.modules.get("app.agents.evaluation.prompts")
    if prompts_mod is not None and hasattr(prompts_mod, "build_evaluation_llm"):
        return prompts_mod.build_evaluation_llm
    from app.infrastructure.providers.gemini_llm import build_evaluation_llm as _fallback

    return _fallback


def extract_json_object(text: str) -> str:
    """Extrait le premier objet JSON valide d'une chaîne LLM."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("JSON non trouvé dans la réponse LLM.")
    return text[start : end + 1]


def _extract_score(value: Any) -> Optional[float]:
    """Convertit une valeur LLM en score borné [0.0, 10.0]."""
    try:
        score = float(value)
    except (TypeError, ValueError):
        return None
    return max(0.0, min(10.0, score))


def _parse_evaluation_json(raw_text: str) -> dict[str, Any]:
    """Parse le JSON de réponse d'évaluation d'une paire Q/R."""
    return json.loads(extract_json_object(raw_text))


def _parse_synthese_json(raw_text: str) -> dict[str, Any]:
    """Parse le JSON de réponse de synthèse globale."""
    return json.loads(extract_json_object(raw_text))


async def evaluate_single_qa(
    question: str,
    reponse: str,
    rag_top_k: int,
) -> QuestionEvaluation:
    """
    Évalue une paire Q/R individuelle via LLM avec contexte RAG Few-Shot.

    Returns:
        QuestionEvaluation avec les scores et le feedback.
    """
    from app.services.eval_rag_service import build_rag_context_for_question

    rag_context = build_rag_context_for_question(
        question, top_k=rag_top_k, answer=reponse,
    )
    prompt = build_evaluation_prompt(question, reponse, rag_context)

    eval_result = QuestionEvaluation(
        question=question,
        reponse=reponse,
        rag_context=rag_context,
    )

    try:
        llm = _resolve_llm_factory()()
        raw_text = await llm.generate(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=prompt,
        )
        raw_text = raw_text.strip()
        parsed = _parse_evaluation_json(raw_text)

        eval_result.score_pertinence = _extract_score(parsed.get("score_pertinence"))
        eval_result.score_clarte = _extract_score(parsed.get("score_clarte"))
        eval_result.score_coherence = _extract_score(parsed.get("score_coherence"))
        eval_result.score_maitrise_technique = _extract_score(parsed.get("score_maitrise_technique"))
        eval_result.score_soft_skills = _extract_score(parsed.get("score_soft_skills"))
        eval_result.score_argumentation = _extract_score(parsed.get("score_argumentation"))
        eval_result.commentaire = str(parsed.get("commentaire", ""))
        eval_result.forces = parsed.get("forces", [])
        eval_result.faiblesses = parsed.get("faiblesses", [])
        eval_result.evaluation_error = ""

    except Exception as e:
        logger.error(
            "Évaluation LLM échouée pour la question (%.50s...): %s",
            question, str(e),
        )
        eval_result.evaluation_error = str(e)[:200]
        eval_result.commentaire = f"Erreur lors de l'évaluation LLM : {str(e)[:100]}"

    return eval_result


async def generate_synthese(
    evaluations: list[QuestionEvaluation],
) -> dict[str, Any]:
    """
    Génère la synthèse globale via LLM à partir des évaluations individuelles.

    Returns:
        Dict avec synthese_globale, forces_globales, faiblesses_globales, recommandation.
    """
    if not evaluations:
        return {
            "synthese_globale": "Aucune évaluation disponible.",
            "forces_globales": [],
            "faiblesses_globales": [],
            "recommandation": "En attente",
            "recommandation_justification": "",
        }

    resume_lines = ["Synthèse des évaluations par question :", ""]
    for i, e in enumerate(evaluations, 1):
        resume_lines.append(f"Question {i}: {e.question[:80]}...")
        resume_lines.append(f"Moyenne : {e.moyenne():.1f}/10")
        resume_lines.append(f"Forces : {'; '.join(e.forces[:2])}")
        resume_lines.append(f"Faiblesses : {'; '.join(e.faiblesses[:2])}")
        resume_lines.append(f"Commentaire : {e.commentaire[:150]}")
        resume_lines.append("")

    resume_lines.append("Moyennes globales :")
    scores_dict: dict[str, list[Optional[float]]] = {}
    for e in evaluations:
        for k, v in e.to_scores_dict().items():
            scores_dict.setdefault(k, []).append(v)

    for k, v_list in scores_dict.items():
        numeric_scores = [v for v in v_list if v is not None]
        if numeric_scores:
            resume_lines.append(f"  {k} : {sum(numeric_scores)/len(numeric_scores):.2f}/10")

    resume_text = "\n".join(resume_lines)

    default_result = {
        "synthese_globale": "Synthèse générée automatiquement à partir des scores.",
        "forces_globales": [],
        "faiblesses_globales": [],
        "recommandation": "En attente",
        "recommandation_justification": "",
    }

    try:
        llm = _resolve_llm_factory()()
        raw_text = await llm.generate(
            system_prompt=SYNTHESE_PROMPT,
            user_prompt=resume_text,
        )
        raw_text = raw_text.strip()
        parsed = _parse_synthese_json(raw_text)

        return {
            "synthese_globale": str(parsed.get("synthese_globale", default_result["synthese_globale"])),
            "forces_globales": parsed.get("forces_globales", []),
            "faiblesses_globales": parsed.get("faiblesses_globales", []),
            "recommandation": str(parsed.get("recommandation", default_result["recommandation"])),
            "recommandation_justification": str(parsed.get("recommandation_justification", "")),
        }
    except Exception as e:
        logger.error("Génération de synthèse LLM échouée : %s", str(e))
        return default_result


__all__ = [
    "_extract_score",
    "evaluate_single_qa",
    "extract_json_object",
    "generate_synthese",
]

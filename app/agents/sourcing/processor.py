"""
Point d'entrée du traitement d'un CV PDF via l'agent de sourcing.

Extrait de l'ancien ``app/agents/sourcing_agent.py`` : le flux principal
``process_pdf_cv`` qui combine l'extraction Gemini structurée et la
conversion vers ``StructuredCV``. Le texte brut retourné est la
représentation JSON propre du CV structuré.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from app.agents.sourcing.gemini_client import (
    _extract_cv_via_gemini_structured,
    _gemini_data_to_structured,
)
from app.agents.sourcing.types import StructuredCV

logger = logging.getLogger("smartrecrut-ai-agent")


async def process_pdf_cv(pdf_path: Path) -> tuple[str, StructuredCV]:
    """
    Point d'entrée principal pour le traitement d'un CV PDF.

    Chemin unique : Gemini structured output avec ``response_schema`` Pydantic.
    Si Gemini est indisponible, une ``ValueError`` est levée afin d'éviter la
    pollution MongoDB par des données heuristiques.

    Returns:
        Tuple (texte_brut_propre, CV structuré).

    Raises:
        ValueError: si le PDF est introuvable ou si Gemini échoue.
    """
    if not pdf_path.exists():
        raise ValueError(f"PDF non trouvé: {pdf_path}")

    gemini_data = _extract_cv_via_gemini_structured(pdf_path)
    if gemini_data is None:
        raise ValueError(
            f"Impossible de structurer le CV: {pdf_path}\n"
            f"Gemini structuré n'a pas répondu après plusieurs tentatives.\n"
            f"Vérifiez que GOOGLE_API_KEY est définie dans .env et que "
            f"le modèle gemini-3.6-flash est accessible."
        )

    # Texte brut = représentation JSON propre du CV (pas de pollutions).
    cv_text = json.dumps(gemini_data, ensure_ascii=False, indent=2)

    structured = _gemini_data_to_structured(gemini_data)

    if structured.langues:
        for l in structured.langues:
            if any(kw in l["langue"].lower() for kw in ["licence", "master", "bac", "diplôme"]):
                logger.warning("Pollution détectée dans langues! Nettoyage Gemini insuffisant.")

    logger.info(
        "CV structuré via Gemini: %s (%d compétences, %d expériences, %d langues, %d diplômes)",
        structured.nom or "?",
        len(structured.competences),
        len(structured.experiences),
        len(structured.langues),
        len(structured.diplomes),
    )
    return cv_text, structured


__all__ = ["process_pdf_cv"]

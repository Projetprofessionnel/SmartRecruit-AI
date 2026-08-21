"""
Module canonique des clients Gemini de l'agent de sourcing.

Point d'entrée historique du paquet ``app.agents.sourcing``. La logique a
été réorganisée par responsabilité :

- ``pdf_ocr.py`` → extraction structurée d'un CV PDF via Gemini (OCR + structured output)

Ce module conserve la conversion ``_gemini_data_to_structured`` et
l'extraction depuis texte brut (``extract_structured_cv_from_text``), et
réexporte l'OCR PDF pour conserver une compatibilité totale avec les imports
existants (``app.agents.sourcing.gemini_client``).
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Optional

import pydantic

from app.agents.sourcing.pdf_ocr import _extract_cv_via_gemini_structured
from app.agents.sourcing.prompts import GEMINI_TEXT_EXTRACTION_PROMPT
from app.agents.sourcing.text_extraction import _fallback_extract_from_text
from app.agents.sourcing.types import CVDataSchema, StructuredCV

logger = logging.getLogger("smartrecrut-ai-agent")

# Modèle Gemini utilisé pour l'extraction structurée depuis texte brut.
GEMINI_TEXT_MODEL = "gemini-3.5-flash"


def _gemini_data_to_structured(data: dict[str, Any]) -> StructuredCV:
    """Convertit les données Gemini en StructuredCV legacy."""
    experiences_text: list[str] = []
    for exp in data.get("experiences", []):
        parts = []
        if exp.get("poste"):
            parts.append(f"Poste : {exp['poste']}")
        if exp.get("entreprise"):
            parts.append(f"Entreprise : {exp['entreprise']}")
        if exp.get("duree"):
            parts.append(f"Durée : {exp['duree']}")
        if exp.get("description"):
            parts.append(f"Description : {exp['description']}")
        if parts:
            experiences_text.append("\n".join(parts))

    langues_legacy: list[dict[str, str]] = [
        {"langue": l["langue"], "niveau": l.get("niveau", "")}
        for l in data.get("langues", [])
    ]

    return StructuredCV(
        nom=data.get("nom"),
        email=data.get("email"),
        telephone=data.get("telephone"),
        localisation=data.get("localisation"),
        profil=data.get("profil"),
        competences=data.get("competences", []),
        experience_years=data.get("experience_years"),
        diplomes=data.get("diplomes", []),
        certifications=data.get("certifications", []),
        langues=langues_legacy,
        centres_interet=data.get("centres_interet", []),
        experiences=experiences_text,
    )


async def extract_structured_cv_from_text(cv_text: str, max_retries: int = 3) -> StructuredCV:
    """
    Extrait les données structurées d'un CV à partir de son texte brut via Gemini.

    Fallback : parsing heuristique simple si Gemini est indisponible.

    Returns:
        Un StructuredCV (toujours, même partiel).
    """
    if not cv_text or not cv_text.strip():
        logger.warning("extract_structured_cv_from_text: cv_text vide, retour StructuredCV vide")
        return StructuredCV()

    try:
        from google import genai  # type: ignore[import]
        from google.genai import types  # type: ignore[import]

        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            logger.warning("GOOGLE_API_KEY non définie — fallback extraction simple.")
            return _fallback_extract_from_text(cv_text)

        client = genai.Client(api_key=api_key)

        prompt = GEMINI_TEXT_EXTRACTION_PROMPT.replace("{}", cv_text[:15000], 1)

        generate_content_config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=CVDataSchema,
            temperature=0.1,
        )

        chat = client.chats.create(
            model=GEMINI_TEXT_MODEL,
            config=generate_content_config,
        )

        for attempt in range(max_retries):
            try:
                response = chat.send_message(prompt)

                if response.parsed is not None:
                    parsed: CVDataSchema = response.parsed
                    data = parsed.model_dump()
                    logger.info(
                        "Gemini text structuré réussi: %s (%d compétences, %d expériences)",
                        data.get("nom", "?"),
                        len(data.get("competences", [])),
                        len(data.get("experiences", [])),
                    )
                    return _gemini_data_to_structured(data)

                raw_text = response.text or ""
                if raw_text.strip():
                    try:
                        data = json.loads(raw_text)
                        validated = CVDataSchema(**data)
                        return _gemini_data_to_structured(validated.model_dump())
                    except (json.JSONDecodeError, pydantic.ValidationError):
                        if attempt < max_retries - 1:
                            continue
                        break

            except Exception as e:
                error_str = str(e)
                if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                    wait = 2 ** attempt * 5
                    logger.warning("Gemini rate limit, tentative %d/%d, attente %ds", attempt + 1, max_retries, wait)
                    time.sleep(wait)
                else:
                    logger.error("Gemini text extraction error: %s", error_str[:200])
                    if attempt < max_retries - 1:
                        continue
                    break

    except ImportError as e:
        logger.warning("Import manquant pour Gemini: %s", str(e))

    logger.warning("Gemini indisponible, fallback extraction heuristique")
    return _fallback_extract_from_text(cv_text)


__all__ = [
    "_extract_cv_via_gemini_structured",
    "_gemini_data_to_structured",
    "extract_structured_cv_from_text",
]

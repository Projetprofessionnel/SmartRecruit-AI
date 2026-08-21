"""
Extraction structurée d'un CV PDF via Gemini (OCR + structured output).

Extrait de l'ancien ``app/agents/sourcing/gemini_client.py`` : la fonction
``_extract_cv_via_gemini_structured`` convertit chaque page du PDF en image
(pdf2image), envoie le lot à Gemini avec le schéma ``CVDataSchema`` et
retourne le dictionnaire structuré. La fonction est réexportée par le module
canonique ``app.agents.sourcing.gemini_client`` pour la rétrocompatibilité.
"""

from __future__ import annotations

import io
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Optional

import pydantic

from app.agents.sourcing.prompts import GEMINI_EXTRACTION_PROMPT
from app.agents.sourcing.types import CVDataSchema

logger = logging.getLogger("smartrecrut-ai-agent")

# Modèle Gemini utilisé pour l'extraction OCR structurée des PDF.
GEMINI_STRUCTURED_MODEL = "gemini-3.5-flash"


def _extract_cv_via_gemini_structured(pdf_path: Path, max_retries: int = 3) -> Optional[dict[str, Any]]:
    """
    Extraction structurée d'un CV PDF via Gemini (OCR + structured output).

    Returns:
        Le dictionnaire structuré, ou ``None`` si l'extraction échoue.
    """
    try:
        import pdf2image
        from google import genai  # type: ignore[import]
        from google.genai import types  # type: ignore[import]

        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            logger.warning("GOOGLE_API_KEY non définie — Gemini structuré indisponible.")
            return None

        if not pdf_path.exists():
            logger.warning("PDF non trouvé: %s", pdf_path)
            return None

        client = genai.Client(api_key=api_key)

        images = pdf2image.convert_from_path(str(pdf_path), dpi=200)
        logger.info("Gemini structured : %d page(s) converties depuis %s", len(images), pdf_path.name)

        contents: list[Any] = [GEMINI_EXTRACTION_PROMPT]

        for img in images:
            img_bytes = io.BytesIO()
            img.save(img_bytes, format="PNG")
            img_bytes.seek(0)
            contents.append(types.Part.from_bytes(data=img_bytes.getvalue(), mime_type="image/png"))

        generate_content_config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=CVDataSchema,
            temperature=0.1,
        )

        # Session Chat one-shot : conformité avec l'API recommandée du SDK
        # (Chat.send_message au lieu de Models.generate_content).
        chat = client.chats.create(
            model=GEMINI_STRUCTURED_MODEL,
            config=generate_content_config,
        )

        last_error: Optional[Exception] = None
        for attempt in range(max_retries):
            try:
                response = chat.send_message(contents)

                if response.parsed is not None:
                    parsed: CVDataSchema = response.parsed
                    data = parsed.model_dump()
                    logger.info(
                        "Gemini structuré réussi pour %s : %s (%d compétences, %d expériences, %d langues)",
                        pdf_path.name,
                        data.get("nom", "?"),
                        len(data.get("competences", [])),
                        len(data.get("experiences", [])),
                        len(data.get("langues", [])),
                    )
                    return data

                raw_text = response.text or ""
                if raw_text.strip():
                    try:
                        data = json.loads(raw_text)
                        validated = CVDataSchema(**data)
                        logger.info(
                            "Gemini text fallback OK pour %s : %s",
                            pdf_path.name,
                            validated.nom,
                        )
                        return validated.model_dump()
                    except (json.JSONDecodeError, pydantic.ValidationError) as parse_err:
                        logger.warning("Gemini text fallback échoué: %s", str(parse_err)[:150])
                        last_error = parse_err
                        continue

            except Exception as e:
                last_error = e
                error_str = str(e)
                if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                    wait = 2 ** attempt * 5
                    logger.warning(
                        "Gemini rate limit (429), tentative %d/%d, attente %ds",
                        attempt + 1, max_retries, wait,
                    )
                    time.sleep(wait)
                else:
                    logger.error("Gemini erreur %s: %s", pdf_path.name, error_str[:200])
                    break

        logger.error(
            "Gemini structuré échoué pour %s après %d tentatives",
            pdf_path.name, max_retries,
        )
        return None

    except ImportError as e:
        logger.warning("Import manquant pour Gemini structuré: %s", str(e))
        return None
    except Exception as e:
        logger.error("Erreur Gemini structuré %s: %s", pdf_path.name, str(e)[:200])
        return None


__all__ = ["_extract_cv_via_gemini_structured"]

"""
Module canonique de l'agent de sourcing : extraction structurée des CV.

Point d'entrée historique du paquet ``app.agents.sourcing``. La logique a été
réorganisée par responsabilité :

- ``types.py``            → Schémas Pydantic (CVDataSchema) et dataclass StructuredCV
- ``prompts.py``          → prompts système pour l'extraction Gemini
- ``text_extraction.py``  → fallback heuristique depuis texte brut
- ``pdf_extraction.py``   → extraction du texte brut d'un PDF (PyMuPDF/pdfminer)
- ``gemini_client.py``    → clients Gemini (PDF OCR + texte) et conversion StructuredCV
- ``processor.py``        → point d'entrée de traitement d'un CV PDF (process_pdf_cv)

Ce module réexporte les symboles publics pour conserver une compatibilité
totale avec les imports existants (``app.agents.sourcing_agent``).
"""

from __future__ import annotations

from app.agents.sourcing.gemini_client import (
    _extract_cv_via_gemini_structured,
    _gemini_data_to_structured,
    extract_structured_cv_from_text,
)
from app.agents.sourcing.pdf_extraction import (
    _extract_with_pdfminer,
    _extract_with_pymupdf,
    _normalize_text,
    extract_text_from_pdf,
)
from app.agents.sourcing.processor import process_pdf_cv
from app.agents.sourcing.prompts import (
    GEMINI_EXTRACTION_PROMPT,
    GEMINI_TEXT_EXTRACTION_PROMPT,
)
from app.agents.sourcing.text_extraction import _fallback_extract_from_text
from app.agents.sourcing.types import (
    CVDataSchema,
    ExperienceItem,
    LangueItem,
    StructuredCV,
)

__all__ = [
    "CVDataSchema",
    "ExperienceItem",
    "GEMINI_EXTRACTION_PROMPT",
    "GEMINI_TEXT_EXTRACTION_PROMPT",
    "LangueItem",
    "StructuredCV",
    "_extract_cv_via_gemini_structured",
    "_extract_with_pdfminer",
    "_extract_with_pymupdf",
    "_fallback_extract_from_text",
    "_gemini_data_to_structured",
    "_normalize_text",
    "extract_structured_cv_from_text",
    "extract_text_from_pdf",
    "process_pdf_cv",
]

"""Paquet de l'agent de sourcing : extraction structurée des CV."""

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

"""
Extraction du texte brut d'un PDF (CV / fiche de poste).

Extrait de l'ancien ``app/agents/sourcing_agent.py`` : moteurs PyMuPDF puis
pdfminer en fallback, et normalisation du texte via
``app.utils.text_utils.normalize_text``.
"""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger("smartrecrut-ai-agent")


def _normalize_text(text: str) -> str:
    """Normalise les espaces et retours à la ligne consécutifs.

    Délègue à l'utilitaire partagé ``app.utils.text_utils.normalize_text``
    pour garantir un comportement unique à travers le backend.
    """
    from app.utils.text_utils import normalize_text

    return normalize_text(text)


def _extract_with_pymupdf(pdf_path: Path) -> str:
    """Extraction du texte brut d'un PDF via PyMuPDF (fitz)."""
    try:
        import fitz

        doc = fitz.open(str(pdf_path))
        if len(doc) == 0:
            logger.warning("Le PDF %s semble vide.", pdf_path.name)
            doc.close()
            return ""
        pages_text: list[str] = [str(page.get_text("text") or "") for page in doc]
        doc.close()
        raw = "\n".join(pages_text)
        text = _normalize_text(raw)
        if text:
            logger.info("PyMuPDF a extrait %d caractères: %s", len(text), pdf_path.name)
        else:
            logger.info("PyMuPDF n'a extrait aucun texte de %s (PDF probablement scanné)", pdf_path.name)
        return text
    except ImportError:
        logger.warning("PyMuPDF (fitz) non installé.")
        return ""
    except Exception as e:
        logger.error("PyMuPDF a échoué sur %s: %s", pdf_path.name, str(e))
        return ""


def _extract_with_pdfminer(pdf_path: Path) -> str:
    """Fallback d'extraction de texte via pdfminer.six."""
    try:
        from pdfminer.high_level import extract_text  # type: ignore[import-untyped]
        text: str = extract_text(str(pdf_path))
        if text:
            text = _normalize_text(text)
            logger.info("pdfminer a extrait %d caractères: %s", len(text), pdf_path.name)
        else:
            logger.info("pdfminer n'a extrait aucun texte de %s", pdf_path.name)
        return text
    except ImportError:
        logger.warning("pdfminer.six non installé — fallback indisponible.")
        return ""
    except Exception as e:
        logger.error("pdfminer a échoué sur %s: %s", pdf_path.name, str(e))
        return ""


def extract_text_from_pdf(pdf_path: Path) -> str:
    """
    Extrait le texte brut d'un PDF (pour le RAG statique).

    N'utilise PAS Gemini. Pour l'extraction structurée, utiliser
    ``process_pdf_cv()``.

    Stratégie : PyMuPDF, puis pdfminer en fallback.
    Retourne ``""`` si tous les moteurs échouent.
    """
    if not pdf_path.exists():
        logger.warning("PDF non trouvé: %s", str(pdf_path))
        return ""

    text = _extract_with_pymupdf(pdf_path)
    if text:
        return text

    text = _extract_with_pdfminer(pdf_path)
    if text:
        logger.info("Fallback pdfminer réussi pour %s", pdf_path.name)
        return text

    logger.error("Aucun moteur n'a pu extraire de texte du PDF: %s", pdf_path.name)
    return ""


__all__ = [
    "_extract_with_pdfminer",
    "_extract_with_pymupdf",
    "_normalize_text",
    "extract_text_from_pdf",
]

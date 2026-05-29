from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger("recruteur-agent")

@dataclass(frozen=True)
class InterviewContext:
    """
    Contient le contexte RAG "Long Context" injecté dans le prompt système.
    """
    cv_text: str
    job_description_text: str

def _normalize_text(text: str) -> str:
    """Nettoyage minimal pour éviter de saturer inutilement le contexte."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def _safe_read_text(path: Path) -> str:
    """Lit un fichier texte de manière robuste."""
    try:
        if not path.exists() or not path.is_file():
            return ""
        return path.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        logger.error("Erreur lecture TXT %s: %s", str(path), str(e))
        return ""

def _safe_read_pdf_text(path: Path) -> str:
    """Extrait le texte d'un PDF via PyMuPDF (fitz)."""
    try:
        if not path.exists() or not path.is_file():
            return ""

        import fitz  # PyMuPDF

        doc = fitz.open(str(path))
        pages_text = []
        for page in doc:
            pages_text.append(page.get_text("text") or "")

        raw = "\n".join(pages_text)
        return _normalize_text(raw)
    except Exception as e:
        logger.error("Erreur extraction PDF %s: %s", str(path), str(e))
        return ""

def _load_best_source(*, pdf_path: Path, txt_path: Path) -> str:
    """Charge d'abord le PDF, sinon fallback TXT."""
    pdf_text = _safe_read_pdf_text(pdf_path)
    if pdf_text:
        logger.info("RAG chargé via PDF: %s", str(pdf_path))
        return pdf_text

    txt_text = _safe_read_text(txt_path)
    if txt_text:
        logger.info("RAG chargé via TXT (fallback): %s", str(txt_path))
        return _normalize_text(txt_text)

    return ""

def load_interview_context(
    *,
    data_dir: str = "data",
    cv_pdf_filename: str = "cv.pdf",
    cv_txt_filename: str = "cv.txt",
    job_description_pdf_filename: str = "job_description.pdf",
    job_description_txt_filename: str = "job_description.txt",
) -> InterviewContext:
    """
    Charge le CV et la fiche de poste pour enrichir le prompt système.
    """
    base_dir = Path(data_dir)

    cv_text = _load_best_source(
        pdf_path=base_dir / cv_pdf_filename, 
        txt_path=base_dir / cv_txt_filename
    )
    job_description_text = _load_best_source(
        pdf_path=base_dir / job_description_pdf_filename, 
        txt_path=base_dir / job_description_txt_filename
    )

    return InterviewContext(cv_text=cv_text, job_description_text=job_description_text)
"""
Contexte RAG "Long Context" injecté dans le prompt système de l'agent vocal.

Le contenu est chargé depuis les fichiers de ``data/`` : CV et fiche de
poste. En cas d'absence de fichier, une chaîne vide est renvoyée afin de
préserver la réactivité du worker (pas d'échec runtime, pas de latence
ajoutée).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

logger = logging.getLogger("smartrecrut-ai-agent")


@dataclass(frozen=True)
class InterviewContext:
    """
    Conteneur des textes RAG (CV + fiche de poste) pour le prompt système.

    Le contenu est chargé depuis ``data/`` ; une chaîne vide est utilisée
    lorsqu'un document est absent.
    """

    cv_text: str
    job_description_text: str


def _normalize_text(text: str) -> str:
    """
    Nettoie le texte sans dénaturer sa structure : espaces multiples et
    retours à la ligne consécutifs sont réduits.

    Délègue à l'utilitaire partagé ``app.utils.text_utils.normalize_text``.
    """
    from app.utils.text_utils import normalize_text

    return normalize_text(text)


def _safe_read_text(path: Path) -> str:
    """
    Lit un fichier texte de manière robuste.

    Retourne ``""`` si le fichier est absent ou en erreur (permissions,
    encodage, etc.).
    """
    try:
        if not path.exists() or not path.is_file():
            return ""
        return path.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        logger.error("Erreur lecture TXT %s: %s", str(path), str(e))
        return ""


def _safe_read_pdf_text(path: Path) -> str:
    """
    Extrait le texte d'un PDF via PyMuPDF (fitz).

    Retourne ``""`` si le fichier est absent ou si l'extraction échoue.
    """
    try:
        if not path.exists():
            logger.debug("Fichier PDF non trouvé à l'emplacement: %s", path.absolute())
            return ""

        import fitz

        doc = fitz.open(str(path))
        if len(doc) == 0:
            logger.warning("Le PDF %s semble vide.", path.name)
            doc.close()
            return ""

        pages_text: list[str] = []
        for page in doc:
            pages_text.append(str(page.get_text("text") or ""))
        doc.close()

        text = _normalize_text("\n".join(pages_text))
        if text:
            logger.info("Extraction PDF réussie via PyMuPDF (%d caractères): %s", len(text), path.name)
        else:
            logger.info("PyMuPDF n'a extrait aucun texte de %s (PDF probablement scanné)", path.name)
        return text
    except Exception as e:
        logger.error("Erreur extraction PDF %s: %s", str(path), str(e))
        return ""


def _load_best_source(
    *,
    pdf_path: Path,
    txt_path: Path,
) -> str:
    """
    Charge d'abord le PDF, sinon fallback TXT.

    Retourne ``""`` si les deux sont absents ou invalides.
    """
    pdf_text = _safe_read_pdf_text(pdf_path)
    if pdf_text:
        logger.info("RAG chargé via PDF: %s", str(pdf_path))
        return pdf_text

    txt_text = _safe_read_text(txt_path)
    if txt_text:
        logger.info("RAG chargé via TXT (fallback): %s", str(txt_path))
        return _normalize_text(txt_text)

    logger.info(
        "RAG indisponible (PDF absent ou vide + TXT absent ou vide): pdf=%s txt=%s",
        str(pdf_path),
        str(txt_path),
    )
    return ""


def _scan_directory_files(directory: str, extensions: set[str]) -> list[Path]:
    """Liste les fichiers d'un dossier correspondant aux extensions données."""
    scan_dir = Path(directory)
    if not scan_dir.exists() or not scan_dir.is_dir():
        return []
    result: list[Path] = []
    try:
        for entry in sorted(scan_dir.iterdir()):
            if entry.is_file() and entry.suffix.lower() in extensions:
                result.append(entry)
    except Exception as e:
        logger.error("Erreur lors du scan de %s : %s", directory, str(e))
    return result


def _load_first_file(files: list[Path]) -> str:
    """
    Charge le texte du premier fichier trouvé dans la liste.

    Les PDFs sont essayés en priorité, puis les fichiers TXT.
    """
    for f in files:
        if f.suffix.lower() == ".pdf":
            text = _safe_read_pdf_text(f)
            if text:
                return text

    for f in files:
        if f.suffix.lower() == ".txt":
            text = _safe_read_text(f)
            if text:
                return _normalize_text(text)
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

    Priorité :
    1) data/cvs/ (tous les PDFs/TXTs, premier trouvé)
    2) Fallback data/cv.pdf + data/job_description.pdf
    3) Fallback data/cv.txt + data/job_description.txt

    Robustesse : un fichier manquant produit un contexte partiel ou vide,
    sans jamais casser le worker.
    """
    try:
        base_dir = Path(data_dir)
        if not base_dir.is_absolute():
            base_dir = Path.cwd() / data_dir

        cvs_dir = base_dir / "cvs"
        cv_files = _scan_directory_files(str(cvs_dir), {".pdf", ".txt"})
        cv_text = _load_first_file(cv_files)

        jd_dir = base_dir / "job_description"
        jd_files = _scan_directory_files(str(jd_dir), {".txt", ".pdf", ".md"})
        job_description_text = _load_first_file(jd_files)

        if not cv_text:
            cv_pdf_path = base_dir / cv_pdf_filename
            cv_txt_path = base_dir / cv_txt_filename
            cv_text = _load_best_source(pdf_path=cv_pdf_path, txt_path=cv_txt_path)
            if cv_text:
                logger.info("RAG CV chargé depuis fallback racine data/")

        if not job_description_text:
            jd_pdf_path = base_dir / job_description_pdf_filename
            jd_txt_path = base_dir / job_description_txt_filename
            job_description_text = _load_best_source(
                pdf_path=jd_pdf_path, txt_path=jd_txt_path,
            )
            if job_description_text:
                logger.info("RAG JD chargé depuis fallback racine data/")

        logger.info(
            "Contexte RAG chargé : cv=%d car., jd=%d car.",
            len(cv_text), len(job_description_text),
        )
        return InterviewContext(cv_text=cv_text, job_description_text=job_description_text)
    except Exception:
        logger.exception("Échec load_interview_context")
        return InterviewContext(cv_text="", job_description_text="")

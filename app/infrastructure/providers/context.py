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
    Contient le contexte RAG "Long Context" injecté dans le prompt système.

    Notes :
    - Le contenu est chargé depuis des fichiers localisés dans `data/`.
    - En cas d'absence de fichier (PDF et TXT), on renvoie une chaîne vide afin de
      préserver la réactivité (pas d'échec runtime, pas de latence ajoutée).
    """

    cv_text: str
    job_description_text: str


def _normalize_text(text: str) -> str:
    """
    Nettoyage minimal pour éviter de saturer inutilement le contexte :
    - normalise la casse/espaces (supprime les espaces multiples, trim)
    - conserve la structure globale du texte (lignes) sans sur-nettoyer.
    """
    # Remplace les espaces multiples (incluant tabulations) par un seul espace
    # et réduit les retours à la ligne consécutifs.
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _safe_read_text(path: Path) -> str:
    """
    Lit un fichier texte de manière robuste.

    - Si le fichier n'existe pas : retourne "".
    - Si une erreur survient (permissions, encodage, etc.) : retourne "".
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
    Extrait le texte d'un PDF — utilise Gemini OCR en priorité (comme sourcing_agent),
    avec fallback PyMuPDF.

    - Si le fichier n'existe pas : retourne "".
    - En cas d'erreur d'extraction : retourne "" (pour garder le worker robuste).
    """
    try:
        if not path.exists():
            logger.debug("Fichier PDF non trouvé à l'emplacement: %s", path.absolute())
            return ""

        # 1) Gemini OCR en priorité (réutilise _extract_with_gemini de sourcing_agent)
        try:
            from app.agents.sourcing_agent import _extract_with_gemini
            gemini_text = _extract_with_gemini(path)
            if gemini_text:
                logger.info("Extraction PDF réussie via Gemini OCR (%d caractères): %s", len(gemini_text), path.name)
                return gemini_text
        except Exception as e:
            logger.debug("Gemini OCR indisponible pour %s: %s", path.name, str(e))

        # 2) Fallback PyMuPDF (fitz)
        import fitz

        doc = fitz.open(str(path))
        if len(doc) == 0:
            logger.warning("Le PDF %s semble vide.", path.name)
            return ""
            
        pages_text = []
        for page in doc:
            pages_text.append(page.get_text("text") or "")

        raw = "\n".join(pages_text)
        text = _normalize_text(raw)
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

    Retourne "" si les deux sont absents/invalides.
    Ajoute des logs pour tracer ce qui a été réellement utilisé.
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
    """Charge le texte du premier fichier trouvé dans la liste (PDF prioritaire)."""
    # Essayer d'abord les PDFs
    for f in files:
        if f.suffix.lower() == ".pdf":
            text = _safe_read_pdf_text(f)
            if text:
                return text
    # Fallback sur les TXTs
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
    1) data/cvs/ (tous les PDFs/TXTs, prend le premier trouvé)
    2) Fallback data/cv.pdf + data/job_description.pdf
    3) Fallback data/cv.txt + data/job_description.txt

    Chemins (Docker) :
    - dans le conteneur, le working dir est /app
    - donc `data_dir="data"` correspond à /app/data/

    Robustesse :
    - si un fichier est manquant : on renvoie un contexte partiel/vide sans casser le worker.
    """
    try:
        # On force la résolution du chemin par rapport à la racine du projet
        # si data_dir est relatif
        base_dir = Path(data_dir)
        if not base_dir.is_absolute():
            base_dir = Path.cwd() / data_dir

        logger.info("CTX STEP 1 — base_dir=%s", base_dir.absolute())

        # 1) Scan du dossier data/cvs/ (tous les PDFs/TXTs)
        cvs_dir = base_dir / "cvs"
        logger.info("CTX STEP 1a — scanning %s", cvs_dir)
        cv_files = _scan_directory_files(str(cvs_dir), {".pdf", ".txt"})
        logger.info("CTX STEP 1b — found %d CV files", len(cv_files))

        logger.info("CTX STEP 1c — loading first CV file")
        cv_text = _load_first_file(cv_files)
        logger.info("CTX STEP 1d — cv_text length=%d", len(cv_text))

        # 2) Scan du dossier data/job_description/ (tous les PDFs/TXTs)
        jd_dir = base_dir / "job_description"
        logger.info("CTX STEP 2a — scanning %s", jd_dir)
        jd_files = _scan_directory_files(str(jd_dir), {".txt", ".pdf", ".md"})
        logger.info("CTX STEP 2b — found %d JD files", len(jd_files))

        logger.info("CTX STEP 2c — loading first JD file")
        job_description_text = _load_first_file(jd_files)
        logger.info("CTX STEP 2d — jd_text length=%d", len(job_description_text))

        # 3) Fallback : fichiers fixes à la racine data/
        if not cv_text:
            logger.info("CTX STEP 3a — CV fallback to root data/")
            cv_pdf_path = base_dir / cv_pdf_filename
            cv_txt_path = base_dir / cv_txt_filename
            cv_text = _load_best_source(pdf_path=cv_pdf_path, txt_path=cv_txt_path)
            if cv_text:
                logger.info("RAG CV chargé depuis fallback racine data/")

        if not job_description_text:
            logger.info("CTX STEP 3b — JD fallback to root data/")
            jd_pdf_path = base_dir / job_description_pdf_filename
            jd_txt_path = base_dir / job_description_txt_filename
            job_description_text = _load_best_source(pdf_path=jd_pdf_path, txt_path=jd_txt_path)
            if job_description_text:
                logger.info("RAG JD chargé depuis fallback racine data/")

        logger.info("CTX STEP 4 — returning InterviewContext")
        return InterviewContext(cv_text=cv_text, job_description_text=job_description_text)
    except Exception:
        logger.exception("CTX FAILED in load_interview_context")
        return InterviewContext(cv_text="", job_description_text="")

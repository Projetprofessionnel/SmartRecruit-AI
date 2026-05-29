from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

logger = logging.getLogger("recruteur-agent")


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
    Extrait le texte d'un PDF via PyMuPDF (fitz).

    - Si le fichier n'existe pas : retourne "".
    - En cas d'erreur d'extraction : retourne "" (pour garder le worker robuste).
    """
    try:
        if not path.exists():
            logger.debug("Fichier PDF non trouvé à l'emplacement: %s", path.absolute())
            return ""

        import fitz  # PyMuPDF

        doc = fitz.open(str(path))
        if len(doc) == 0:
            logger.warning("Le PDF %s semble vide.", path.name)
            return ""
            
        pages_text = []
        for page in doc:
            # get_text("text") extrait le texte brut d'une page
            pages_text.append(page.get_text("text") or "")

        raw = "\n".join(pages_text)
        text = _normalize_text(raw)
        logger.info("Extraction PDF réussie (%d caractères): %s", len(text), path.name)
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
    1) data/cv.pdf + data/job_description.pdf
    2) fallback data/cv.txt + data/job_description.txt

    Chemins (Docker) :
    - dans le conteneur, le working dir est /app
    - donc `data_dir="data"` correspond à /app/data/

    Robustesse :
    - si un fichier est manquant : on renvoie un contexte partiel/vide sans casser le worker.
    """
    # On force la résolution du chemin par rapport à la racine du projet
    # si data_dir est relatif
    base_dir = Path(data_dir)
    if not base_dir.is_absolute():
        # On suppose que l'on tourne depuis la racine du projet (cas Docker standard)
        base_dir = Path.cwd() / data_dir

    logger.debug("Recherche des documents RAG dans: %s", base_dir.absolute())

    cv_pdf_path = base_dir / cv_pdf_filename
    cv_txt_path = base_dir / cv_txt_filename
    jd_pdf_path = base_dir / job_description_pdf_filename
    jd_txt_path = base_dir / job_description_txt_filename

    cv_text = _load_best_source(pdf_path=cv_pdf_path, txt_path=cv_txt_path)
    job_description_text = _load_best_source(pdf_path=jd_pdf_path, txt_path=jd_txt_path)

    return InterviewContext(cv_text=cv_text, job_description_text=job_description_text)

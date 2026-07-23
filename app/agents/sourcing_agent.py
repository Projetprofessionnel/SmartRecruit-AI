from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger("smartrecrut-ai-agent")


# ---------------- TYPES ----------------
@dataclass(frozen=True)
class StructuredCV:
    nom: Optional[str]
    email: Optional[str]
    competences: list[str]
    experience_years: Optional[int]
    diplomes: list[str]


# ---------------- PDF EXTRACTION (réutilise la logique de context.py) ----------------

def _normalize_text(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_text_from_pdf(pdf_path: Path) -> str:
    """
    Extrait le texte d'un PDF via PyMuPDF (fitz), avec fallback OCR.

    Étape 1 : essaie PyMuPDF (texte sélectionnable).
    Étape 2 : si texte vide (< 50 car), tente easyocr (PDF scanné).
    Retourne "" si les deux échouent.
    """
    try:
        if not pdf_path.exists():
            logger.warning("PDF non trouvé: %s", str(pdf_path))
            return ""

        import fitz  # PyMuPDF

        doc = fitz.open(str(pdf_path))
        if len(doc) == 0:
            logger.warning("Le PDF %s semble vide.", pdf_path.name)
            return ""

        # Étape 1 : extraction texte sélectionnable
        pages_text = []
        for page in doc:
            pages_text.append(page.get_text("text") or "")
        doc.close()

        raw = "\n".join(pages_text)
        text = _normalize_text(raw)

        # Si le texte extrait est significatif, on le retourne directement
        if len(text) > 50:
            logger.info("Extraction PDF réussie (%d caractères): %s", len(text), pdf_path.name)
            return text

        # Étape 2 : fallback OCR (PDF scanné)
        logger.info("Texte insuffisant (%d car), tentative OCR pour %s", len(text), pdf_path.name)
        try:
            import easyocr
            import numpy as np

            reader = easyocr.Reader(["fr", "en"], gpu=False, verbose=False)
            # Ré-ouvrir le PDF pour OCR
            doc = fitz.open(str(pdf_path))
            ocr_pages = []
            for page in doc:
                # Render page to image (200 DPI)
                mat = fitz.Matrix(2.0, 2.0)  # 144 DPI
                pix = page.get_pixmap(matrix=mat)
                img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                    pix.height, pix.width, pix.n
                )
                # easyocr expects RGB
                if pix.n == 4:
                    img = img[:, :, :3]
                elif pix.n == 1:
                    img = np.stack([img] * 3, axis=-1).squeeze()

                results = reader.readtext(img, paragraph=True)
                page_text = " ".join([text for _, text, _ in results])
                ocr_pages.append(page_text)
            doc.close()

            text = _normalize_text("\n".join(ocr_pages))
            if text:
                logger.info("OCR réussi (%d caractères): %s", len(text), pdf_path.name)
                return text
            else:
                logger.warning("OCR n'a rien extrait pour %s", pdf_path.name)
                return ""
        except ImportError:
            logger.warning("easyocr non installé — impossible d'OCR le PDF scanné %s", pdf_path.name)
            return ""
        except Exception as e:
            logger.error("Erreur OCR pour %s: %s", pdf_path.name, str(e))
            return ""

    except Exception as e:
        logger.error("Erreur extraction PDF %s: %s", str(pdf_path), str(e))
        return ""


# ---------------- HELPERS (regex light) ----------------
_EMAIL_RE = re.compile(r"[\w\.-]+@[\w\.-]+\.\w+", re.IGNORECASE)

_NAME_LINE_RE = re.compile(
    r"^(?:nom|name|candidat)\s*[:\-]\s*(?P<name>[A-Za-zÀ-ÖØ-öø-ÿ'\- ]{3,})$",
    re.IGNORECASE | re.MULTILINE,
)

_YEARS_RE = re.compile(
    r"(?P<years>\d{1,2})\s*(?:\+?\s*)?(?:an(?:s)?|year(?:s)?|ans\s*d['']?exp(?:erience)?|d['']?exp)",
    re.IGNORECASE,
)

_DIPLOMA_LINE_RE = re.compile(
    r"^(?P<diploma>.*?(?:Licence|Master|M[aA]itrise|Bac|Baccalaur[eé]|Doctorat|PhD|Dipl[ôo]me|Degree)[^$\n]{0,120})$",
    re.IGNORECASE | re.MULTILINE,
)

_COMPETENCE_SECTION_RE = re.compile(
    r"(?:(?:comp[eé]tences|skills|technologies|outils|tooling)\s*[:\-])(?P<body>.+)$",
    re.IGNORECASE | re.MULTILINE | re.DOTALL,
)

_LIST_SPLIT_RE = re.compile(r"[,\u2022•;/\|]\s*")


def _normalize_item(item: str) -> str:
    item = item.strip()
    item = re.sub(r"\s{2,}", " ", item)
    item = item.strip(" .:-")
    return item


def _extract_email(text: str) -> Optional[str]:
    m = _EMAIL_RE.search(text or "")
    return m.group(0).strip() if m else None


def _extract_name(text: str) -> Optional[str]:
    m = _NAME_LINE_RE.search(text or "")
    if not m:
        return None
    name = _normalize_item(m.group("name"))
    return name or None


def _extract_competences(text: str, *, limit: int = 20) -> list[str]:
    raw = text or ""

    m = _COMPETENCE_SECTION_RE.search(raw)
    candidates: list[str] = []
    if m:
        body = m.group("body") or ""
        body = body[:1200]
        parts = _LIST_SPLIT_RE.split(body)
        for p in parts:
            item = _normalize_item(p)
            if not item:
                continue
            if len(item) > 60:
                continue
            candidates.append(item)

    if not candidates:
        tokens = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ0-9\+#\.\-]{1,30}", raw)
        allow = set()
        for t in tokens:
            tl = t.lower()
            if len(tl) < 3:
                continue
            if any(k in tl for k in ["python", "docker", "sql", "postgres", "django", "fastapi", "react", "node", "kubernetes", "aws", "gcp", "azure", "linux", "redis", "celery", "mongodb", "motor", "typescript", "javascript", "git"]):
                allow.add(t)
            elif re.match(r"^(?:[A-Z]{2,}|\w+)$", t) and any(ch in t for ch in "+#.-"):
                allow.add(t)

        candidates = [_normalize_item(x) for x in allow]
        candidates = [c for c in candidates if c]

    out: list[str] = []
    seen = set()
    for c in candidates:
        k = c.lower()
        if k in seen:
            continue
        seen.add(k)
        out.append(c)
        if len(out) >= limit:
            break
    return out


def _extract_experience_years(text: str) -> Optional[int]:
    raw = text or ""
    years = _YEARS_RE.findall(raw)
    if years:
        try:
            vals = [int(y) for y in years if y is not None]
            if vals:
                return max(vals)
        except Exception:
            return None
    return None


def _extract_diplomes(text: str, *, limit: int = 10) -> list[str]:
    raw = text or ""
    matches = _DIPLOMA_LINE_RE.findall(raw)

    diplomes: list[str] = []
    for m in matches:
        item = _normalize_item(m)
        if not item:
            continue
        if len(item) > 140:
            continue
        diplomes.append(item)
        if len(diplomes) >= limit:
            break

    out: list[str] = []
    seen = set()
    for d in diplomes:
        k = d.lower()
        if k in seen:
            continue
        seen.add(k)
        out.append(d)
    return out


async def extract_structured_cv_from_text(cv_text: str) -> StructuredCV:
    """
    Pipeline autonome (async) :
    - prend le texte brut extrait du PDF
    - applique des règles légères pour structurer
    """
    nom = _extract_name(cv_text)
    email = _extract_email(cv_text)
    competences = _extract_competences(cv_text)
    experience_years = _extract_experience_years(cv_text)
    diplomes = _extract_diplomes(cv_text)

    return StructuredCV(
        nom=nom,
        email=email,
        competences=competences,
        experience_years=experience_years,
        diplomes=diplomes,
    )


async def process_pdf_cv(pdf_path: Path) -> tuple[str, StructuredCV]:
    """
    Point d'entrée principal pour le traitement d'un CV PDF.

    Étapes :
    1) Extrait le texte du PDF
    2) Structure le CV (nom, email, compétences, etc.)

    Retourne (texte_brut, cv_structuré).
    """
    cv_text = extract_text_from_pdf(pdf_path)
    if not cv_text:
        raise ValueError(f"Impossible d'extraire du texte du PDF: {pdf_path}")

    structured = await extract_structured_cv_from_text(cv_text)
    return cv_text, structured

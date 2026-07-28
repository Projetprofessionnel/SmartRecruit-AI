from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger("smartrecrut-ai-agent")


# ---------------- TYPES ----------------
@dataclass(frozen=True)
class StructuredCV:
    nom: Optional[str] = None
    email: Optional[str] = None
    telephone: Optional[str] = None
    localisation: Optional[str] = None
    profil: Optional[str] = None
    competences: list[str] = field(default_factory=list)
    experience_years: Optional[int] = None
    diplomes: list[str] = field(default_factory=list)
    certifications: list[str] = field(default_factory=list)
    langues: list[dict[str, str]] = field(default_factory=list)
    centres_interet: list[str] = field(default_factory=list)
    experiences: list[str] = field(default_factory=list)


# ---------------- PDF EXTRACTION ----------------


def _normalize_text(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _normalize_text_before_extraction(text: str) -> str:
    """
    Normalise le texte issu de Gemini OCR pour le rendre compatible
    avec les extracteurs regex.

    Transformations :
    - Supprime les marqueurs markdown de titres (###, ##, #) devant les sections connues
    - Supprime les balises ** ** autour de sous-titres de sections
    - Remplace les puces Unicode (●, •, ▪) par -, -
    - Supprime les lignes décoratives de séparation (---)
    """
    # 1) Supprime les ### ## # devant les titres de sections connues
    text = re.sub(
        r"(?m)^#+\s*(?=(?:PROFIL|PROFILE|RÉSUMÉ|RESUME|OBJECTIF|OBJECTIF|COMPÉTENCES|COMPETENCES|SKILLS|TECHNOLOGIES|OUTILS|TOOLING|EXPÉRIENCES|EXPERIENCES|EXPÉRIENCE|EXPERIENCE|PROFESSIONNELLES?|PROFESSIONAL|WORK|EMPLOI|EMPLOYMENT|FORMATIONS|FORMATION|EDUCATION|DIPLÔMES|DIPLOMES|DEGREES|CERTIFICATIONS?|CERTS?|LANGUES|LANGUAGES|CENTRES|INTERÊTS|INTERETS|LOISIRS|HOBBIES))",
        "",
        text,
    )

    # 2) Supprime les séparateurs ---
    text = re.sub(r"(?m)^[-–—]{3,}\s*$", "", text)

    # 3) Remplace les puces ● • ▪ par -
    text = text.replace("●", "-").replace("•", "-").replace("▪", "-")

    # 4) Supprime les **bold** markdown autour des titres de sections et sous-titres
    #    (lignes qui ne contiennent que du texte en gras **...** sur une ligne)
    text = re.sub(r"(?m)^\*\*(.+?)\*\*\s*$", r"\1", text)

    # 5) Nettoie les lignes vides multiples
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def _extract_with_pymupdf(pdf_path: Path) -> str:
    """Extraction via PyMuPDF (fitz)."""
    try:
        import fitz  # PyMuPDF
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
    """Fallback extraction via pdfminer.six."""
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


def _extract_with_gemini(pdf_path: Path, max_retries: int = 3) -> str:
    """
    OCR via Gemini Vision API (google-genai).

    Utilise un prompt structuré pour capturer TOUTES les sections
    du CV : profil, compétences, expériences, formations, certifications,
    langues, centres d'intérêt.

    Inclut un retry avec backoff exponentiel sur erreur 429 (rate limit).
    """
    try:
        import os
        import time
        import pdf2image
        from google import genai  # type: ignore[import]
        from google.genai import types  # type: ignore[import]

        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            logger.warning("GOOGLE_API_KEY non définie — Gemini OCR indisponible.")
            return ""

        client = genai.Client(api_key=api_key)
        model = "gemini-3.5-flash"

        images = pdf2image.convert_from_path(str(pdf_path), dpi=200)
        ocr_pages: list[str] = []

        for idx, img in enumerate(images):
            import io
            img_bytes = io.BytesIO()
            img.save(img_bytes, format="PNG")
            img_bytes.seek(0)

            prompt = (
                "Tu es un extracteur de CV. Extrais TOUT le texte visible de cette page de CV "
                "en français ou anglais, SANS rien omettre, SANS résumer, SANS reformuler.\n\n"
                "Conserve EXACTEMENT :\n"
                "- Le nom complet du candidat\n"
                "- Les coordonnées (email, téléphone, adresse/localisation)\n"
                "- Le profil / résumé / objectif professionnel\n"
                "- La liste complète des compétences techniques et transversales\n"
                "- Les expériences professionnelles (dates, entreprises, postes, missions)\n"
                "- Les formations et diplômes (dates, institutions, intitulés)\n"
                "- Les certifications (nom, date, organisme)\n"
                "- Les langues et niveaux\n"
                "- Les centres d'intérêt / loisirs\n\n"
                "GARDE la mise en forme d'origine : titres de sections en gras (**), "
                "listes à puces, tirets, retours à la ligne.\n"
                "Ne supprime AUCUNE ligne, même si elle te semble peu importante."
            )

            # Retry avec backoff exponentiel sur 429
            last_error: Exception | None = None
            for attempt in range(max_retries):
                try:
                    response = client.models.generate_content(
                        model=model,
                        contents=[
                            prompt,
                            types.Part.from_bytes(data=img_bytes.getvalue(), mime_type="image/png"),
                        ],
                    )
                    page_text = response.text or ""
                    ocr_pages.append(page_text)
                    logger.debug("Gemini OCR page %d/%d: %d caractères", idx + 1, len(images), len(page_text))
                    last_error = None
                    break
                except Exception as e:
                    last_error = e
                    error_str = str(e)
                    # 429 = rate limit → attendre avec backoff
                    if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                        wait = 2 ** attempt * 5  # 5s, 10s, 20s
                        logger.warning(
                            "Gemini rate limit (429) page %d/%d, tentative %d/%d, attente %ds",
                            idx + 1, len(images), attempt + 1, max_retries, wait,
                        )
                        time.sleep(wait)
                    else:
                        # Erreur non récupérable → abandonner cette page
                        logger.error(
                            "Gemini OCR erreur page %d/%d (non récupérable): %s",
                            idx + 1, len(images), error_str[:200],
                        )
                        break

            if last_error is not None:
                # Toutes les tentatives ont échoué pour cette page
                logger.error(
                    "Gemini OCR page %d/%d échouée après %d tentatives: %s",
                    idx + 1, len(images), max_retries, str(last_error)[:200],
                )
                ocr_pages.append("")

        text = _normalize_text("\n".join(ocr_pages))
        if text:
            logger.info("Gemini OCR a extrait %d caractères: %s", len(text), pdf_path.name)
        else:
            logger.info("Gemini OCR n'a extrait aucun texte de %s", pdf_path.name)
        return text
    except ImportError:
        logger.warning("google-genai non installé — Gemini OCR indisponible.")
        return ""
    except Exception as e:
        logger.error("Gemini OCR a échoué sur %s: %s", pdf_path.name, str(e))
        return ""


def extract_text_from_pdf(pdf_path: Path) -> str:
    """
    Extrait le texte d'un PDF — **Gemini OCR en priorité absolue**.

    Stratégie :
      1. Gemini Vision API OCR — capte tout le texte même sur PDF scanné
      2. PyMuPDF (fitz) — fallback si Gemini indisponible
      3. pdfminer.six   — fallback pour PDFs textuels complexes

    Retourne "" si tous les moteurs échouent.
    """
    if not pdf_path.exists():
        logger.warning("PDF non trouvé: %s", str(pdf_path))
        return ""

    # 1) Gemini OCR en priorité — toujours essayé en premier
    logger.info("Gemini OCR (priorité) pour %s...", pdf_path.name)
    text = _extract_with_gemini(pdf_path)
    if text:
        return text

    # 2) PyMuPDF — fallback
    text = _extract_with_pymupdf(pdf_path)
    if text:
        logger.info("Fallback PyMuPDF réussi pour %s", pdf_path.name)
        return text

    # 3) pdfminer — dernier fallback
    text = _extract_with_pdfminer(pdf_path)
    if text:
        logger.info("Fallback pdfminer réussi pour %s", pdf_path.name)
        return text

    logger.error(
        "Aucun moteur n'a pu extraire de texte du PDF: %s. "
        "Vérifiez que GOOGLE_API_KEY est définie dans .env.",
        pdf_path.name,
    )
    return ""


# ---------------- HELPERS (regex light) ----------------


_EMAIL_RE = re.compile(r"[\w\.-]+@[\w\.-]+\.\w+", re.IGNORECASE)

_PHONE_RE = re.compile(
    r"(?:\+?\d{1,4}[\s.-]?)?\(?\d{2,4}\)?[\s.-]?\d{2,4}[\s.-]?\d{2,4}[\s.-]?\d{2,4}",
)

_LOCALISATION_RE = re.compile(
    r"(?:à|Douala|Yaoundé|Paris|Lyon|Marseille|Abidjan|Dakar|Casablanca|Tunis|Alger)\s*[,:]\s*([A-Za-zÀ-ÖØ-öø-ÿ\s\-]+)",
    re.IGNORECASE,
)

_SECTION_SPLIT_RE = re.compile(
    r"(?:^|\n)\*{0,3}#{0,3}\s*(?P<title>"
    r"(?:PROFIL|PROFILE|RÉSUMÉ|RESUME|OBJECTIF|OBJECTIVE)"
    r"|(?:COMPÉTENCES|COMPETENCES|SKILLS|TECHNOLOGIES|OUTILS|TOOLING)"
    r"|(?:EXPÉRIENCES|EXPERIENCES|EXPÉRIENCE|EXPERIENCE|PROFESSIONNELLES|PROFESSIONAL|WORK|EMPLOI|EMPLOYMENT)"
    r"|(?:FORMATIONS|FORMATION|EDUCATION|DIPLÔMES|DIPLOMES|DEGREES)"
    r"|(?:CERTIFICATIONS|CERTIFICATION|CERTS)"
    r"|(?:LANGUES|LANGUAGES)"
    r"|(?:CENTRES\s*D['’]INTÉRÊT|CENTRES\s*D['’]INTERET|INTERÊTS|INTERETS|LOISIRS|HOBBIES)"
    r")\s*\*{0,3}#{0,3}\s*$",
    re.IGNORECASE | re.MULTILINE,
)

_LIST_SPLIT_RE = re.compile(r"[,\u2022•;/\|•\-]\s*")

HARDCODED_SKILLS = [
    "python", "docker", "sql", "postgres", "django", "fastapi", "react", "node",
    "kubernetes", "aws", "gcp", "azure", "linux", "redis", "celery", "mongodb",
    "motor", "typescript", "javascript", "git", "pandas", "numpy", "pyspark",
    "spark", "nlp", "machine learning", "laravel", "php", "html", "css",
    "flutter", "dart", "java", "spring", "mysql", "teradata", "cloudera",
    "github", "gitlab", "jira", "confluence", "symfony",
]


def _normalize_item(item: str) -> str:
    item = item.strip()
    item = re.sub(r"\s{2,}", " ", item)
    item = item.strip(" .:-*#")
    return item


def _extract_email(text: str) -> Optional[str]:
    m = _EMAIL_RE.search(text or "")
    return m.group(0).strip() if m else None


def _extract_telephone(text: str) -> Optional[str]:
    if not text:
        return None
    # Ignorer les longs chiffres (IDs, codes)
    for m in _PHONE_RE.finditer(text):
        candidate = m.group(0).strip()
        # Un téléphone a entre 7 et 15 chiffres
        digits = re.sub(r"\D", "", candidate)
        if 7 <= len(digits) <= 15:
            return candidate
    return None


def _extract_localisation(text: str) -> Optional[str]:
    if not text:
        return None
    # Cherche des patterns comme "Douala, Cameroun" ou "Paris, France"
    m = re.search(
        r"(?P<ville>[A-Za-zÀ-ÖØ-öø-ÿ\-]{3,})\s*[,;]\s*(?P<pays>[A-Za-zÀ-ÖØ-öø-ÿ\-]{3,})",
        text,
    )
    if m:
        return f"{_normalize_item(m.group('ville'))}, {_normalize_item(m.group('pays'))}"
    return None


def _extract_name(text: str) -> Optional[str]:
    """Extrait le nom complet depuis les premières lignes du CV."""
    if not text:
        return None
    lines = text.strip().split("\n")
    # Cherche dans les 10 premières lignes (hors titre en gras **Data Analyst Junior**)
    for i in range(min(10, len(lines))):
        line = lines[i].strip().strip("*").strip()
        # Ignorer les lignes trop courtes, les emails, les titres, les URLs
        if len(line) < 5:
            continue
        if "@" in line:
            continue
        if line.startswith("http"):
            continue
        if re.match(r"^[\d\s+()/-]{5,}$", line):  # que des chiffres = téléphone
            continue
        # Ignorer les titres de poste / intitulés de sections / LinkedIn
        lower = line.lower()
        if any(kw in lower for kw in ["analyst", "junior", "senior", "developer", "engineer",
                                        "linkedin", "github", "in/", "com/", ".com"]):
            continue
        if lower.strip().startswith(("profil", "compétence", "skill", "langue", "formation",
                                      "éducation", "certification", "expérience", "centre")):
            continue
        # Un nom complet contient au moins un prénom et un nom
        if re.match(r"^[A-Za-zÀ-ÖØ-öø-ÿ'\- ]{8,80}$", line):
            parts = line.split()
            if 2 <= len(parts) <= 5:
                # Vérifie que c'est en majuscules (noms sur CV sont souvent en majuscules)
                return _normalize_item(line)
    return None


def _extract_profil(text: str) -> Optional[str]:
    """Extrait le paragraphe de profil / résumé."""
    if not text:
        return None
    # Cherche après un titre PROFIL / PROFILE / RÉSUMÉ / RESUME / OBJECTIF
    # Note: le titre peut être suivi de ":"
    m = re.search(
        r"(?:PROFIL|PROFILE|RÉSUMÉ|RESUME|OBJECTIF|OBJECTIVE)\s*:?\s*\n+\s*(?P<profil>.{50,600}?)(?:\n\s*(?:COMPÉTENCES|COMPETENCES|SKILLS|EXPÉRIENCES|EXPERIENCES|FORMATION|EDUCATION)|\Z)",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    if m:
        profil = _normalize_item(m.group("profil"))
        return profil if len(profil) > 20 else None
    return None


def _extract_competences(text: str, *, limit: int = 30) -> list[str]:
    if not text:
        return []
    raw = text

    # Stratégie 1 : chercher la section COMPÉTENCES / SKILLS
    m = re.search(
        r"(?:COMPÉTENCES|COMPETENCES|SKILLS|TECHNOLOGIES|OUTILS|TOOLING)\s*[\n:]+(?P<body>.+?)(?:\n\s*\*{0,3}#{0,3}\s*(?:EXPÉRIENCES?|EXPERIENCES?|FORMATION|EDUCATION|CERTIFICATIONS|LANGUES|CENTRES)|$)",
        raw,
        re.IGNORECASE | re.DOTALL,
    )

    candidates: list[str] = []
    if m:
        body = m.group("body") or ""
        body = body[:2000]
        # Split sur ligne, puis sur séparateurs
        for line in body.split("\n"):
            line = line.strip().strip("*")
            if not line or line.startswith("**"):
                continue
            # Si la ligne contient des : c'est une catégorie (ex: "Frameworks: Pandas, NumPy")
            if ":" in line and len(line) < 40:
                # Prendre ce qui est après le :
                parts = line.split(":", 1)
                if len(parts) > 1:
                    for item in _LIST_SPLIT_RE.split(parts[1]):
                        item = _normalize_item(item)
                        if item and len(item) > 1 and len(item) < 50:
                            candidates.append(item)
            else:
                for item in _LIST_SPLIT_RE.split(line):
                    item = _normalize_item(item)
                    if item and len(item) > 1 and len(item) < 50:
                        candidates.append(item)

    # Stratégie 2 : fallback sur mots-clés techniques connus
    if not candidates:
        for token in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ0-9\+#\.\-]{1,30}", raw):
            tl = token.lower()
            if any(k in tl for k in HARDCODED_SKILLS):
                candidates.append(_normalize_item(token))

    # Dédoublonnage propre
    out: list[str] = []
    seen = set()
    for c in candidates:
        k = c.lower().strip(".").strip()
        if k in seen or not k:
            continue
        seen.add(k)
        out.append(c)
        if len(out) >= limit:
            break

    return out


def _extract_experience_years(text: str) -> Optional[int]:
    if not text:
        return None
    raw = text
    years = re.findall(
        r"(?P<years>\d{1,2})\s*(?:\+?\s*)?(?:an(?:s)?|year(?:s)?|ans\s*d['']?exp(?:erience)?|d['']?exp)",
        raw,
        re.IGNORECASE,
    )
    if years:
        try:
            vals = [int(y) for y in years if y is not None]
            if vals:
                return max(vals)
        except Exception:
            return None

    # Sinon estimer via les dates d'expériences pro
    dates = re.findall(r"(\d{2}/\d{4})\s*[-–]\s*(\d{2}/\d{4}|(?:aujourd['']hui|présent|present|now|today))", raw, re.IGNORECASE)
    if dates:
        total_months = 0
        for start, end in dates:
            try:
                s_month, s_year = int(start[:2]), int(start[3:])
                if end.lower() in ("aujourd'hui", "présent", "present", "now", "today"):
                    e_month, e_year = 7, 2026  # approximation date courante
                else:
                    e_month, e_year = int(end[:2]), int(end[3:])
                total_months += (e_year - s_year) * 12 + (e_month - s_month)
            except Exception:
                pass
        if total_months > 0:
            return max(1, total_months // 12)

    return None


def _extract_diplomes(text: str, *, limit: int = 10) -> list[str]:
    if not text:
        return []
    raw = text

    # Cherche dans la section FORMATION / EDUCATION
    m = re.search(
        r"(?:FORMATION|EDUCATION|DIPLÔMES|DIPLOMES|DEGREES)\s*[\n:]+(?P<body>.+?)(?:\n\s*\*{0,3}#{0,3}\s*(?:CERTIFICATIONS?|LANGUES?|EXPÉRIENCES?|COMPÉTENCES?|CENTRES)|$)",
        raw,
        re.IGNORECASE | re.DOTALL,
    )

    candidates: list[str] = []
    if m:
        body = m.group("body")
        # Lignes contenant des mots-clés de diplôme
        for line in body.split("\n"):
            line = line.strip().strip("*#").strip()
            if not line:
                continue
            if re.search(
                r"(?:Licence|Master|M[aA]itrise|Bac|Baccalaur[eé]at|Doctorat|PhD|Dipl[ôo]me|Degree|BTS|DUT|CAP|BEP|MBA|Ingénieur)",
                line,
                re.IGNORECASE,
            ):
                candidates.append(line)

    # Fallback: chercher dans tout le texte
    if not candidates:
        for m2 in re.finditer(
            r"^(?P<diploma>.*?(?:Licence|Master|M[aA]itrise|Bac|Baccalaur[eé]at|Doctorat|PhD|Dipl[ôo]me|Degree|BTS|DUT|MBA|Ingénieur)[^$\n]{0,120})$",
            raw,
            re.IGNORECASE | re.MULTILINE,
        ):
            item = _normalize_item(m2.group("diploma"))
            if item and len(item) <= 140:
                candidates.append(item)

    out: list[str] = []
    seen = set()
    for d in candidates:
        k = d.lower().strip()
        if k in seen:
            continue
        seen.add(k)
        out.append(d)
        if len(out) >= limit:
            break
    return out


def _extract_certifications(text: str, *, limit: int = 10) -> list[str]:
    """Extrait la section certifications du CV."""
    if not text:
        return []
    raw = text
    m = re.search(
        r"(?:CERTIFICATIONS?|CERTS?)\s*[\n:]+(?P<body>.+?)(?:\n\s*\*{0,3}#{0,3}\s*(?:FORMATIONS?|LANGUES?|CENTRES?|EXPÉRIENCES?|COMPÉTENCES?)|$)",
        raw,
        re.IGNORECASE | re.DOTALL,
    )
    candidates: list[str] = []
    if m:
        body = m.group("body")
        for line in body.split("\n"):
            line = line.strip().strip("*#").strip()
            if not line:
                continue
            if len(line) > 5 and len(line) < 200:
                candidates.append(_normalize_item(line))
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


def _extract_langues(text: str) -> list[dict[str, str]]:
    """Extrait les langues et niveaux."""
    if not text:
        return []
    raw = text
    m = re.search(
        r"(?:LANGUES|LANGUAGES)\s*[\n:]+(?P<body>.+?)(?:\n\s*\*{0,3}#{0,3}\s*(?:CENTRES?|INTERÊTS?|LOISIRS?|CERTIFICATIONS?|COMPÉTENCES?)|$)",
        raw,
        re.IGNORECASE | re.DOTALL,
    )
    result: list[dict[str, str]] = []
    if m:
        body = m.group("body")
        for line in body.split("\n"):
            line = line.strip().strip("*#").strip()
            if not line:
                continue
            # Patterns: "Français - Avancé" ou "Français: Avancé" ou "Français (Avancé)"
            mm = re.match(r"^\s*(?P<langue>[A-Za-zÀ-ÖØ-öø-ÿ\-]+)\s*[-–:(\[]\s*(?P<niveau>[A-Za-zÀ-ÖØ-öø-ÿ\-/]+)\s*[-–:)\]]?\s*$", line)
            if mm:
                result.append({
                    "langue": _normalize_item(mm.group("langue")),
                    "niveau": _normalize_item(mm.group("niveau")),
                })
            else:
                # Fallback: ligne simple
                result.append({"langue": _normalize_item(line), "niveau": ""})
    return result


def _extract_centres_interet(text: str) -> list[str]:
    """Extrait les centres d'intérêt."""
    if not text:
        return []
    raw = text
    m = re.search(
        r"(?:CENTRES\s*D['’]INTÉRÊT|CENTRES\s*D['’]INTERET|INTERÊTS|INTERETS|LOISIRS|HOBBIES)\s*[\n:]+(?P<body>.+?)(?:\n\s*\*{0,3}#{0,3}\s*(?:COMPÉTENCES?|LANGUES?|CERTIFICATIONS?|FORMATION|EXPÉRIENCES?)|$)",
        raw,
        re.IGNORECASE | re.DOTALL,
    )
    candidates: list[str] = []
    if m:
        body = m.group("body")
        for line in body.split("\n"):
            line = line.strip().strip("*•-\u2022").strip()
            if not line:
                continue
            if len(line) > 2 and len(line) < 100:
                candidates.append(_normalize_item(line))
    out: list[str] = []
    seen = set()
    for c in candidates:
        k = c.lower()
        if k in seen:
            continue
        seen.add(k)
        out.append(c)
    return out


def _extract_experiences(text: str) -> list[str]:
    """Extrait les expériences professionnelles (description textuelle complète des sections)."""
    if not text:
        return []
    raw = text
    m = re.search(
        r"(?:EXPÉRIENCES?|EXPERIENCES?|EXPÉRIENCE|EXPERIENCE|PROFESSIONNELLES?|PROFESSIONAL|WORK|EMPLOI|EMPLOYMENT)\s*[\n:]+(?P<body>.+?)(?:\n\s*\*{0,3}#{0,3}\s*(?:FORMATION|EDUCATION|CERTIFICATIONS?|DIPLÔMES?|COMPÉTENCES?)|$)",
        raw,
        re.IGNORECASE | re.DOTALL,
    )
    if not m:
        return []
    body = m.group("body").strip()
    # Découper par bloc d'expérience (séparé par --- ou ** entreprise **)
    blocks = re.split(r"\n\s*[-–—]{3,}\s*\n", body)
    experiences: list[str] = []
    for block in blocks:
        block = block.strip()
        if block and len(block) > 20:
            experiences.append(block)
    return experiences


async def extract_structured_cv_from_text(cv_text: str) -> StructuredCV:
    """
    Pipeline d'extraction structurée du CV.

    Prend le texte brut extrait par Gemini (ou fallback) et applique des règles
    regex pour extraire tous les champs pertinents.

    Étape 1 : Normalisation du texte (suppression markdown, puces, séparateurs)
    Étape 2 : Extraction de chaque champ via regex
    """
    # Normaliser avant extraction pour être compatible regex
    normalized = _normalize_text_before_extraction(cv_text)

    nom = _extract_name(normalized)
    email = _extract_email(cv_text)  # utiliser l'original pour les patterns simples
    telephone = _extract_telephone(normalized)
    localisation = _extract_localisation(normalized)
    profil = _extract_profil(normalized)
    competences = _extract_competences(normalized)
    experience_years = _extract_experience_years(normalized)
    diplomes = _extract_diplomes(normalized)
    certifications = _extract_certifications(normalized)
    langues = _extract_langues(normalized)
    centres_interet = _extract_centres_interet(normalized)
    experiences = _extract_experiences(normalized)

    return StructuredCV(
        nom=nom,
        email=email,
        telephone=telephone,
        localisation=localisation,
        profil=profil,
        competences=competences,
        experience_years=experience_years,
        diplomes=diplomes,
        certifications=certifications,
        langues=langues,
        centres_interet=centres_interet,
        experiences=experiences,
    )


async def process_pdf_cv(pdf_path: Path) -> tuple[str, StructuredCV]:
    """
    Point d'entrée principal pour le traitement d'un CV PDF.

    Étapes :
    1) Extrait le texte du PDF (Gemini OCR prioritaire)
    2) Structure le CV (nom, email, compétences, certifications, etc.)

    Retourne (texte_brut, cv_structuré).

    Lève ValueError si l'extraction échoue complètement.
    """
    cv_text = extract_text_from_pdf(pdf_path)
    if not cv_text:
        raise ValueError(
            f"Impossible d'extraire du texte du PDF: {pdf_path}\n"
            f"Aucun moteur (Gemini OCR, PyMuPDF, pdfminer) n'a réussi. "
            f"Vérifiez que GOOGLE_API_KEY est définie dans .env."
        )

    structured = await extract_structured_cv_from_text(cv_text)
    return cv_text, structured

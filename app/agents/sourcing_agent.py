from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional


# ---------------- TYPES ----------------
@dataclass(frozen=True)
class StructuredCV:
    nom: Optional[str]
    email: Optional[str]
    competences: list[str]
    experience_years: Optional[int]
    diplomes: list[str]


# ---------------- HELPERS (regex light) ----------------
_EMAIL_RE = re.compile(r"[\w\.-]+@[\w\.-]+\.\w+", re.IGNORECASE)

# Un peu générique : "Prénom NOM", "Name", "Nom", etc.
# On limite à une ligne courte pour éviter de capter des paragraphes.
_NAME_LINE_RE = re.compile(
    r"^(?:nom|name|candidat)\s*[:\-]\s*(?P<name>[A-Za-zÀ-ÖØ-öø-ÿ'\- ]{3,})$",
    re.IGNORECASE | re.MULTILINE,
)

# Comptage d'années : "3 ans", "3+ années", "5 years", etc.
_YEARS_RE = re.compile(
    r"(?P<years>\d{1,2})\s*(?:\+?\s*)?(?:an(?:s)?|year(?:s)?|ans\s*d['’]?exp(?:erience)?|d['’]?exp)",
    re.IGNORECASE,
)

# Diplômes : capture des lignes qui ressemblent à un diplôme.
_DIPLOMA_LINE_RE = re.compile(
    r"^(?P<diploma>.*?(?:Licence|Master|M[aA]itrise|Bac|Baccalaur[eé]|Doctorat|PhD|Dipl[ôo]me|Degree)[^$\n]{0,120})$",
    re.IGNORECASE | re.MULTILINE,
)

# Sections compétences / skills (tolérant)
_COMPETENCE_SECTION_RE = re.compile(
    r"(?:(?:comp[eé]tences|skills|technologies|outils|tooling)\s*[:\-])(?P<body>.+)$",
    re.IGNORECASE | re.MULTILINE | re.DOTALL,
)

# Séparateurs typiques d'une liste
_LIST_SPLIT_RE = re.compile(r"[,\u2022•;/\|]\s*")


def _normalize_item(item: str) -> str:
    item = item.strip()
    item = re.sub(r"\s{2,}", " ", item)
    # Nettoyage léger de ponctuation de fin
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

    # 1) Essayer de cibler une section dédiée
    m = _COMPETENCE_SECTION_RE.search(raw)
    candidates: list[str] = []
    if m:
        body = m.group("body") or ""
        # Limite à une "fenêtre" raisonnable pour éviter de tout avaler.
        body = body[:1200]
        parts = _LIST_SPLIT_RE.split(body)
        for p in parts:
            item = _normalize_item(p)
            if not item:
                continue
            # Filtrage : éviter des phrases
            if len(item) > 60:
                continue
            candidates.append(item)

    # 2) Fallback : extraction tokenisée "tech-like"
    if not candidates:
        # mots potentiellement techniques (python, docker, sql, react, etc.)
        # On cherche des "mots" et on filtre par longueur et caractères.
        tokens = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ0-9\+#\.\-]{1,30}", raw)
        # Filtre brut
        allow = set()
        for t in tokens:
            tl = t.lower()
            if len(tl) < 3:
                continue
            # heuristique: contient un suffix/terme technique fréquent
            if any(k in tl for k in ["python", "docker", "sql", "postgres", "django", "fastapi", "react", "node", "kubernetes", "aws", "gcp", "azure", "linux", "redis", "celery"]):
                allow.add(t)
            elif re.match(r"^(?:[A-Z]{2,}|\w+)$", t) and any(ch in t for ch in "+#.-"):
                allow.add(t)

        candidates = [_normalize_item(x) for x in allow]
        candidates = [c for c in candidates if c]

    # Dedup + limit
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
        # On prend la plus grande valeur observée (heuristique)
        try:
            vals = [int(y) for y in years if y is not None]
            if vals:
                return max(vals)
        except Exception:
            return None

    # Sinon aucun pattern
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

    # Dedup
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
    # pas de I/O ici, mais on garde async pour intégration multi-agents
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

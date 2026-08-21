"""
Extraction heuristique d'un CV depuis son texte brut.

Extrait de l'ancien ``app/agents/sourcing_agent.py`` : fallback utilisé
quand Gemini est indisponible. Extrait nom, email, compétences et
expériences de base, sans appel API.
"""

from __future__ import annotations

import re
from typing import Optional

from app.agents.sourcing.types import StructuredCV


def _fallback_extract_from_text(cv_text: str) -> StructuredCV:
    """
    Extraction heuristique simple (fallback si Gemini indisponible).

    Extrait nom, email et compétences de base depuis le texte brut.
    """
    nom: Optional[str] = None
    email: Optional[str] = None
    competences: list[str] = []
    experiences: list[str] = []

    email_match = re.search(r'[\w.+-]+@[\w-]+\.[\w.-]+', cv_text)
    if email_match:
        email = email_match.group(0)

    lines = [l.strip() for l in cv_text.split('\n') if l.strip()]
    if lines:
        nom = lines[0]

    in_skills = False
    for line in lines:
        lower = line.lower()
        if any(kw in lower for kw in ['compétences', 'skills', 'compétences clés']):
            in_skills = True
            # La ligne d'en-tête peut contenir les compétences directement
            # (ex: "Compétences : Python, SQL, Machine Learning").
            if ":" in line:
                inline = line.split(":", 1)[1].strip()
                for sep in [",", "|", "•", "-", ";"]:
                    if sep in inline:
                        items = [s.strip() for s in inline.split(sep) if s.strip()]
                        competences.extend(items)
                        break
                else:
                    if inline:
                        competences.append(inline)
                in_skills = False
            continue
        if in_skills:
            if any(kw in lower for kw in ['expérience', 'formation', 'diplôme', 'langue']):
                in_skills = False
                continue
            for sep in [',', '|', '•', '-']:
                if sep in line:
                    skills = [s.strip() for s in line.split(sep) if s.strip()]
                    competences.extend(skills)
                    break
            else:
                competences.append(line)

    in_exp = False
    for line in lines:
        lower = line.lower()
        if any(kw in lower for kw in ['expérience', 'expériences professionnelles']):
            in_exp = True
            continue
        if in_exp:
            if any(kw in lower for kw in ['formation', 'diplôme', 'compétence', 'langue']):
                in_exp = False
                continue
            experiences.append(line)

    return StructuredCV(
        nom=nom,
        email=email,
        competences=list(set(competences)),
        experiences=experiences,
    )


__all__ = ["_fallback_extract_from_text"]

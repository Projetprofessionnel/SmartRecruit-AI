"""
Types et schémas de l'agent de sourcing.

Extraits de l'ancien ``app/agents/sourcing_agent.py`` : schémas Pydantic
utilisés pour le Structured Output Gemini (``CVDataSchema`` et ses sous-types)
et la dataclass legacy ``StructuredCV`` retournée aux consommateurs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from pydantic import BaseModel, Field as PydanticField


class LangueItem(BaseModel):
    """Langue parlée avec son niveau."""

    langue: str
    niveau: str


class ExperienceItem(BaseModel):
    """Poste occupé avec entreprise, durée et description."""

    poste: str
    entreprise: Optional[str] = None
    duree: Optional[str] = None
    description: Optional[str] = None


class CVDataSchema(BaseModel):
    """Structure JSON attendue de Gemini pour l'extraction d'un CV."""

    nom: str
    email: Optional[str] = None
    telephone: Optional[str] = None
    localisation: Optional[str] = None
    profil: Optional[str] = None
    experience_years: int = PydanticField(
        default=0,
        description="Total d'années d'expériences professionnelles cumulées",
    )
    competences: list[str]
    diplomes: list[str]
    certifications: list[str] = []
    langues: list[LangueItem]
    centres_interet: list[str] = []
    experiences: list[ExperienceItem]


@dataclass(frozen=True)
class StructuredCV:
    """Représentation structurée d'un CV (dataclass legacy)."""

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


__all__ = [
    "CVDataSchema",
    "ExperienceItem",
    "LangueItem",
    "StructuredCV",
]

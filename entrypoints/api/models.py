"""
Modèles Pydantic locaux de l'API de consultation RH (``entrypoints.api``).

Extraits de l'ancien ``entrypoints/api.py`` : les schémas de lecture candidat
et de matching sémantique sont isolés ici. ``EvaluationRead`` et ``ReportRead``
restent importés depuis ``app.models.schemas`` (schémas partagés).
"""

from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field

from app.models.schemas import EvaluationRead


class CandidatRead(BaseModel):
    """Candidat lu depuis MongoDB (profil + évaluations)."""

    id: str
    nom: str
    email: str
    telephone: Optional[str] = None
    cv_url: Optional[str] = None
    competences: List[str] = []
    created_at: datetime
    evaluations: List[EvaluationRead] = []

    model_config = {"from_attributes": True}


class ProcessCVResponse(BaseModel):
    """Réponse après traitement d'un CV PDF."""

    candidat_id: str
    nom: str
    email: str
    competences: List[str]
    message: str


class MatchRequest(BaseModel):
    """Requête pour le matching sémantique."""

    jd_text: str = Field(..., description="Texte de la fiche de poste")
    top_k: int = Field(default=5, ge=1, le=20, description="Nombre de CV à retourner")


class MatchedCandidateItem(BaseModel):
    """Un candidat matché dans la shortlist."""

    candidat_id: Optional[str]
    nom: Optional[str]
    email: Optional[str]
    cv_url: Optional[str]
    score_cosinus: float


class MatchResponse(BaseModel):
    """Réponse du matching sémantique."""

    jd_key: str
    matches: List[MatchedCandidateItem]


__all__ = [
    "CandidatRead",
    "MatchedCandidateItem",
    "MatchRequest",
    "MatchResponse",
    "ProcessCVResponse",
]

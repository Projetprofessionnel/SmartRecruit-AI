"""
Modèles Pydantic v2 pour le stockage orienté documents MongoDB.

Remplace les anciennes classes SQLAlchemy par des schémas adaptés à un
stockage NoSQL où les évaluations sont des sous-documents imbriqués dans
le document Candidat.

v2.1.0 : Ajout des 6 scores NLP/ML + forces/faiblesses/synthèse/decision.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from uuid import uuid4


class EvaluationSchema(BaseModel):
    """
    Sous-document évaluation, stocké dans le tableau `evaluations` d'un Candidat.

    Contient désormais :
    - Les 3 scores LLM historiques (pertinence, clarté, cohérence)
    - Les 6 scores NLP/ML (pertinence, clarté, cohérence, maîtrise technique,
      soft skills, argumentation)
    - Les forces, faiblesses et synthèse générées par le NLP/ML
    - La décision RH finale (Validé / Rejeté / En attente)
    """

    id: str = Field(default_factory=lambda: str(uuid4()))

    # Scores LLM (Groq) — conservés pour rétrocompatibilité
    score_pertinence: float = 5.0
    score_clarte: float = 5.0
    score_coherence: float = 5.0
    commentaires_ia: str = ""

    # Scores NLP/ML (6 dimensions)
    score_maitrise_technique: float = 5.0
    score_soft_skills: float = 5.0
    score_argumentation: float = 5.0

    # Analyse qualitative NLP/ML
    forces: list[str] = Field(default_factory=list)
    faiblesses: list[str] = Field(default_factory=list)
    synthese: str = ""

    # Décision RH
    decision: str = Field(
        default="En attente",
        description="Décision finale du manager RH : Validé, Rejeté, ou En attente",
    )
    decision_date: Optional[datetime] = Field(
        default=None,
        description="Date à laquelle la décision RH a été enregistrée",
    )
    decision_commentaire: Optional[str] = Field(
        default=None,
        description="Commentaire du manager RH accompagnant la décision",
    )

    # Transcription
    transcription_complete: str = ""
    date_entretien: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class CandidatSchema(BaseModel):
    """
    Document principal stocké dans la collection `candidats`.

    L'`id` est mappé avec le `_id` MongoDB.
    En écriture, si `id` est None, MongoDB générera un ObjectId automatiquement.
    En lecture, on convertit `_id` en str pour `id`.
    """

    id: Optional[str] = None
    nom: str
    email: str
    telephone: Optional[str] = None
    cv_url: Optional[str] = None
    competences: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    evaluations: list[EvaluationSchema] = Field(default_factory=list)

    model_config = ConfigDict(populate_by_name=True)


# ---------------------------------------------------------------------------
# Schémas pour les endpoints de rapports RH
# ---------------------------------------------------------------------------

class DecisionUpdateRequest(BaseModel):
    """Requête pour mettre à jour la décision RH sur une évaluation."""

    decision: str = Field(
        ...,
        pattern=r"^(Validé|Rejeté|En attente)$",
        description="Décision finale : Validé, Rejeté, ou En attente",
    )
    commentaire: Optional[str] = Field(
        default=None,
        description="Commentaire optionnel du manager RH",
    )


class EvaluationRead(BaseModel):
    """Schéma de lecture d'une évaluation (utilisé dans l'API)."""

    id: str
    score_pertinence: float
    score_clarte: float
    score_coherence: float
    score_maitrise_technique: float
    score_soft_skills: float
    score_argumentation: float
    commentaires_ia: str
    forces: list[str]
    faiblesses: list[str]
    synthese: str
    decision: str
    decision_date: Optional[datetime] = None
    decision_commentaire: Optional[str] = None
    transcription_complete: str
    date_entretien: datetime

    model_config = ConfigDict(from_attributes=True)


class ReportRead(BaseModel):
    """Rapport complet d'un candidat (profil + évaluations)."""

    candidat_id: str
    nom: str
    email: str
    competences: list[str]
    evaluations: list[EvaluationRead]


class DecisionResponse(BaseModel):
    """Réponse après mise à jour de la décision RH."""

    message: str
    evaluation_id: str
    decision: str
    decision_date: datetime

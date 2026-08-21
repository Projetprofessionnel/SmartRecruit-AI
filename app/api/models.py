"""
Modèles Pydantic des requêtes/réponses de l'API Orchestrator.

Extraits de ``app/api/main.py`` pour alléger le point d'entrée et rendre
chaque contrat d'API lisible et testable de manière isolée.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel


class RunPipelineResponse(BaseModel):
    """Réponse du pipeline complet classique (mono-CV)."""

    success: bool
    candidat_id: Optional[str] = None
    nom: Optional[str] = None
    email: Optional[str] = None
    matching_score: float = 0.0
    is_shortlisted: bool = False
    decision_status: str = ""
    room_name: Optional[str] = None
    livekit_token: Optional[str] = None
    interview_token: Optional[str] = None
    evaluation_scores: Optional[Dict[str, float]] = None
    error: Optional[str] = None
    message: str = ""


class EvaluateTranscriptRequest(BaseModel):
    """Requête d'évaluation d'une transcription."""

    candidat_id: str
    transcript: str
    job_description: str = ""


class EvaluateTranscriptResponse(BaseModel):
    """Réponse de l'évaluation d'une transcription."""

    success: bool
    candidat_id: str
    evaluation_scores: Optional[Dict[str, float]] = None
    decision_status: str = ""
    error: Optional[str] = None


class EvaluateBackgroundRequest(BaseModel):
    """Requête d'évaluation en arrière-plan."""

    candidat_id: str
    transcription: str = ""


class SystemStatusResponse(BaseModel):
    """État complet du système pour le dashboard frontend."""

    status: str
    cv_count: int
    cv_files: List[str]
    jd_count: int
    jd_files: List[str]
    mongodb_connected: bool
    redis_connected: bool
    chromadb_connected: bool
    livekit_connected: bool
    workers_registered: int
    pipeline_running: bool
    # Progression des évaluations : la carte frontend passe au vert quand
    # tous les candidats shortlistés sont évalués.
    total_shortlisted: int = 0
    evaluated_count: int = 0
    interviews_completed: int = 0
    all_evaluated: bool = False


class InterviewValidateResponse(BaseModel):
    """Réponse de validation d'un token d'entretien."""

    valid: bool
    candidat_id: Optional[str] = None
    nom: Optional[str] = None
    email: Optional[str] = None
    livekit_token: Optional[str] = None
    livekit_url: Optional[str] = None
    room_name: Optional[str] = None
    message: str = ""


class InterviewEndRequest(BaseModel):
    """Requête de fin d'entretien."""

    candidat_id: str
    transcription: str = ""
    livekit_token: str = ""


class InterviewEndResponse(BaseModel):
    """Réponse de fin d'entretien."""

    success: bool
    evaluation_triggered: bool = False
    message: str = ""

"""
État partagé du graphe d'orchestration LangGraph.

``RecruitmentState`` est un TypedDict qui transite à travers tous les nœuds
du pipeline. Chaque nœud lit et/ou écrit des champs spécifiques.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, TypedDict


class RecruitmentState(TypedDict):
    """
    État global du pipeline de recrutement.

    Champs :
      candidat_id        — identifiant du candidat (généré par le nœud sourcing)
      email              — email extrait du CV
      nom                — nom extrait du CV
      cv_text            — texte brut du CV (extrait du PDF)
      job_description    — texte de la fiche de poste
      matching_score     — score hybride [0.0 – 1.0]
      is_shortlisted     — True si matching_score >= 0.60
      room_name          — salle LiveKit pour l'entretien vocal
      livekit_token      — jeton JWT LiveKit généré pour le candidat
      interview_token    — jeton d'entretien (identique au livekit_token)
      transcript         — transcription de l'entretien vocal
      evaluation_scores  — dict des 6 scores RAG Few-Shot (optionnel)
      decision_status    — statut courant :
                           SOURCED | MATCHED | READY_FOR_INTERVIEW |
                           REJECTED_LOW_SCORE | EVALUATED
      error              — message d'erreur si un nœud échoue
    """

    # Identité du candidat.
    candidat_id: Optional[str]
    email: str
    nom: str

    # Documents.
    cv_text: str
    job_description: str

    # Matching sémantique.
    matching_score: float
    is_shortlisted: bool

    # LiveKit / Entretien vocal.
    room_name: Optional[str]
    livekit_token: Optional[str]
    interview_token: Optional[str]

    # Évaluation.
    transcript: Optional[str]
    evaluation_scores: Optional[Dict[str, float]]

    # Contrôle du pipeline.
    decision_status: str
    error: Optional[str]

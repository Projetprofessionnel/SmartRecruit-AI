"""
État partagé du graphe d'orchestration LangGraph.

RecruitmentState est un TypedDict qui transite à travers tous les nœuds
du pipeline. Chaque nœud lit et/ou écrit des champs spécifiques.
"""

from __future__ import annotations

from typing import TypedDict, Optional, Dict, Any, List


class RecruitmentState(TypedDict):
    """
    État global du pipeline de recrutement.

    Champs :
      candidat_id        – UUID du candidat (généré par le nœud sourcing)
      email              – Email extrait du CV
      nom                – Nom extrait du CV
      cv_text            – Texte brut du CV (extrait du PDF)
      job_description    – Texte de la fiche de poste
      matching_score     – Score de similarité cosinus [0.0 – 1.0]
      is_shortlisted     – True si matching_score >= 0.60
      room_name          – Nom de la salle LiveKit pour l'entretien vocal
      livekit_token      – Jeton JWT LiveKit généré pour le candidat
      transcript         – Transcription de l'entretien vocal
      evaluation_scores  – Dictionnaire des 6 scores NLP/ML (optionnel)
    decision_status    – Statut courant dans le pipeline :
                            SOURCED | MATCHED | READY_FOR_INTERVIEW | REJECTED_LOW_SCORE | EVALUATED
      error              – Message d'erreur si un nœud échoue
    """

    # ── Identité du candidat ──────────────────────────────────────
    candidat_id: Optional[str]
    email: str
    nom: str

    # ── Documents ─────────────────────────────────────────────────
    cv_text: str
    job_description: str

    # ── Matching sémantique ───────────────────────────────────────
    matching_score: float
    is_shortlisted: bool

    # ── LiveKit / Entretien vocal ─────────────────────────────────
    room_name: Optional[str]
    livekit_token: Optional[str]
    interview_token: Optional[str]

    # ── Évaluation ────────────────────────────────────────────────
    transcript: Optional[str]
    evaluation_scores: Optional[Dict[str, float]]

    # ── Contrôle du pipeline ──────────────────────────────────────
    decision_status: str  # SOURCED | MATCHED | READY_FOR_INTERVIEW | REJECTED_LOW_SCORE | EVALUATED
    error: Optional[str]

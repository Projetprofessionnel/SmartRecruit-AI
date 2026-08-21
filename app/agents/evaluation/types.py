"""
Types internes du module d'évaluation RAG Few-Shot.

Extraits de l'ancien ``app/agents/evaluation_agent.py`` pour isoler les
structures de données (QuestionEvaluation, EvaluationReport) et garder
chaque fichier du paquet court et lisible.
"""

from __future__ import annotations

import uuid as uuid_mod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from app.services.eval_rag_service import RagContext


@dataclass
class QuestionEvaluation:
    """Évaluation d'une question/réponse individuelle avec contexte RAG."""

    question: str
    reponse: str
    rag_context: RagContext

    # Scores attribués par le LLM (None si l'évaluation a échoué).
    score_pertinence: Optional[float] = None
    score_clarte: Optional[float] = None
    score_coherence: Optional[float] = None
    score_maitrise_technique: Optional[float] = None
    score_soft_skills: Optional[float] = None
    score_argumentation: Optional[float] = None

    # Feedback qualitatif.
    commentaire: str = ""
    forces: list[str] = field(default_factory=list)
    faiblesses: list[str] = field(default_factory=list)

    # Erreur d'évaluation LLM (si présente, les scores restent None).
    evaluation_error: str = ""

    def to_scores_dict(self) -> dict[str, Optional[float]]:
        """Retourne les 6 scores sous forme de dictionnaire."""
        return {
            "score_pertinence": self.score_pertinence,
            "score_clarte": self.score_clarte,
            "score_coherence": self.score_coherence,
            "score_maitrise_technique": self.score_maitrise_technique,
            "score_soft_skills": self.score_soft_skills,
            "score_argumentation": self.score_argumentation,
        }

    def is_evaluated(self) -> bool:
        """True si tous les scores ont été attribués par le LLM."""
        return (
            self.score_pertinence is not None
            and self.score_clarte is not None
            and self.score_coherence is not None
            and self.score_maitrise_technique is not None
            and self.score_soft_skills is not None
            and self.score_argumentation is not None
        )

    def moyenne(self) -> float:
        """Moyenne des scores attribués (ignore les critères None)."""
        scores = [s for s in self.to_scores_dict().values() if s is not None]
        if not scores:
            return 0.0
        return sum(scores) / len(scores)


def _compute_recommandation_fallback(moyenne_generale: float) -> str:
    """
    Recommandation déterministe basée sur la moyenne générale.

    Barème : >= 7.0 → "A recruter" ; >= 4.0 → "Revoir" ; sinon "Rejeter".
    """
    if moyenne_generale >= 7.0:
        return "A recruter"
    if moyenne_generale >= 4.0:
        return "Revoir"
    return "Rejeter"


def _normalize_recommandation(recommandation: str, moyenne_generale: float) -> str:
    """
    Normalise la recommandation brute du LLM vers l'une des 3 valeurs métier.

    Repli sur le barème déterministe si la valeur n'est pas reconnue.
    """
    import logging

    logger = logging.getLogger("smartrecrut-ai-agent")

    if not recommandation or not recommandation.strip():
        return _compute_recommandation_fallback(moyenne_generale)

    norm = recommandation.strip().lower()
    norm = norm.replace("à", "a").replace("é", "e").replace("è", "e")

    if any(token in norm for token in ("recruter", "recrute", "recruiter", "embaucher")):
        negations = ("ne pas recruter", "pas recruter", "ne pas embaucher", "pas embaucher")
        if any(negation in norm for negation in negations):
            return "Rejeter"
        return "A recruter"

    if any(token in norm for token in ("revoir", "a revoir", "a re examiner", "re-examiner", "reexaminer")):
        return "Revoir"

    if any(token in norm for token in ("rejet", "rejeter", "rejeté", "rejecte", "ecarter", "écarter", "refuser", "refuse")):
        return "Rejeter"

    logger.warning(
        "Recommandation LLM non reconnue (%r) — repli sur le barème déterministe (moyenne=%.2f).",
        recommandation, moyenne_generale,
    )
    return _compute_recommandation_fallback(moyenne_generale)


@dataclass
class EvaluationReport:
    """Rapport d'évaluation complet, agrégé sur toutes les questions."""

    # Identité.
    candidat_email: str = ""
    candidat_nom: str = ""

    # Scores par question.
    evaluations: list[QuestionEvaluation] = field(default_factory=list)

    # Moyennes globales.
    moyenne_pertinence: float = 0.0
    moyenne_clarte: float = 0.0
    moyenne_coherence: float = 0.0
    moyenne_maitrise_technique: float = 0.0
    moyenne_soft_skills: float = 0.0
    moyenne_argumentation: float = 0.0
    moyenne_generale: float = 0.0

    # Synthèse globale générée par le LLM.
    synthese_globale: str = ""
    forces_globales: list[str] = field(default_factory=list)
    faiblesses_globales: list[str] = field(default_factory=list)
    recommandation: str = "En attente"
    recommandation_justification: str = ""

    def compute_averages(self) -> None:
        """
        Calcule les moyennes globales à partir des évaluations individuelles.

        Les évaluations dont les scores sont None (échec LLM) sont exclues.
        """
        evaluated = [e for e in self.evaluations if e.is_evaluated()]
        if not evaluated:
            return

        def _mean(getter) -> float:
            values = [v for v in (getter(e) for e in evaluated) if v is not None]
            if not values:
                return 0.0
            return sum(values) / len(values)

        n = len(evaluated)
        self.moyenne_pertinence = _mean(lambda e: e.score_pertinence)
        self.moyenne_clarte = _mean(lambda e: e.score_clarte)
        self.moyenne_coherence = _mean(lambda e: e.score_coherence)
        self.moyenne_maitrise_technique = _mean(lambda e: e.score_maitrise_technique)
        self.moyenne_soft_skills = _mean(lambda e: e.score_soft_skills)
        self.moyenne_argumentation = _mean(lambda e: e.score_argumentation)
        self.moyenne_generale = (
            (
                self.moyenne_pertinence
                + self.moyenne_clarte
                + self.moyenne_coherence
                + self.moyenne_maitrise_technique
                + self.moyenne_soft_skills
                + self.moyenne_argumentation
            ) / 6
            if n > 0
            else 0.0
        )

    def to_persist_dict(self, transcript: str) -> dict[str, Any]:
        """Convertit le rapport en dictionnaire prêt pour la persistance MongoDB."""
        return {
            "id": str(uuid_mod.uuid4()),
            "score_pertinence": round(self.moyenne_pertinence, 2),
            "score_clarte": round(self.moyenne_clarte, 2),
            "score_coherence": round(self.moyenne_coherence, 2),
            "score_maitrise_technique": round(self.moyenne_maitrise_technique, 2),
            "score_soft_skills": round(self.moyenne_soft_skills, 2),
            "score_argumentation": round(self.moyenne_argumentation, 2),
            "moyenne_generale": round(self.moyenne_generale, 2),
            "commentaires_ia": self.synthese_globale,
            "forces": self.forces_globales,
            "faiblesses": self.faiblesses_globales,
            "synthese": self.synthese_globale,
            "decision": self.recommandation,
            "decision_justification": self.recommandation_justification,
            "decision_date": None,
            "decision_commentaire": None,
            "transcription_complete": transcript,
            "date_entretien": datetime.now(timezone.utc).isoformat(),
            "evaluations_detail": [
                {
                    "question": e.question,
                    "reponse": e.reponse,
                    "scores": e.to_scores_dict(),
                    "commentaire": e.commentaire,
                    "forces": e.forces,
                    "faiblesses": e.faiblesses,
                }
                for e in self.evaluations
            ],
        }

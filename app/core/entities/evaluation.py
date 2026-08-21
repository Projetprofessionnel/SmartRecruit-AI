from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass
class EvaluationEntity:
    """Représentation métier d'une évaluation d'entretien (domaine).

    Classe pure (dataclass) sans dépendance à la persistance, utilisée
    comme objet de valeur dans la couche applicative.

    Attributes:
        candidat_id: Identifiant du candidat évalué.
        score_pertinence: Note de pertinence (0-10).
        score_clarte: Note de clarté (0-10).
        score_coherence: Note de cohérence (0-10).
        transcription_complete: Transcription intégrale de l'entretien.
        commentaires_ia: Commentaires générés par l'IA.
        id: Identifiant unique de l'évaluation (généré automatiquement).
        date_entretien: Date de l'entretien (UTC par défaut).
    """

    candidat_id: uuid.UUID
    score_pertinence: float
    score_clarte: float
    score_coherence: float
    transcription_complete: str
    commentaires_ia: str
    id: uuid.UUID = field(default_factory=uuid.uuid4)
    date_entretien: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc),
    )

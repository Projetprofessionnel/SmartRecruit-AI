from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
import uuid

@dataclass
class EvaluationEntity:
    """Classe pure représentant une Évaluation (Domaine)."""
    candidat_id: uuid.UUID
    score_pertinence: float
    score_clarte: float
    score_coherence: float
    transcription_complete: str
    commentaires_ia: str
    id: uuid.UUID = field(default_factory=uuid.uuid4)
    date_entretien: datetime = field(default_factory=datetime.utcnow)
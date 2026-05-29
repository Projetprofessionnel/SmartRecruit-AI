from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
import uuid
from typing import Optional

@dataclass
class CandidatEntity:
    """Classe pure représentant un Candidat (Domaine)."""
    nom: str
    email: str
    id: uuid.UUID = field(default_factory=uuid.uuid4)
    telephone: Optional[str] = None
    cv_url: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.utcnow)
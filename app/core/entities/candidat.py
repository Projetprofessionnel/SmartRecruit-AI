"""
Entité du domaine représentant un candidat.

Classe pure (dataclass) sans dépendance à la persistance, utilisée comme
objet de valeur dans la couche applicative.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional


@dataclass
class CandidatEntity:
    """Représentation métier d'un candidat dans le pipeline de recrutement."""

    nom: str
    email: str
    id: uuid.UUID = field(default_factory=uuid.uuid4)
    telephone: Optional[str] = None
    cv_url: Optional[str] = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

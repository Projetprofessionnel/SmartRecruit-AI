from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class MatchedCandidateResult:
    candidat_id: Optional[str]
    nom: Optional[str]
    email: Optional[str]
    cv_url: Optional[str]
    score_cosinus: float

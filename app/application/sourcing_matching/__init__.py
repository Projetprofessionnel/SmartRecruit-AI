"""
Module d'application : pipeline autonome de sourcing et de matching.

Expose les types applicatifs et le point d'entrée du pipeline à destination
des couches supérieures (API, orchestration, workers).
"""

from __future__ import annotations

from app.application.sourcing_matching.pipeline import (
    run_sourcing_and_semantic_matching_pipeline,
)
from app.application.sourcing_matching.types import MatchedCandidateResult

__all__ = [
    "MatchedCandidateResult",
    "run_sourcing_and_semantic_matching_pipeline",
]

"""
Module canonique du graphe d'orchestration multi-agents LangGraph.

Point d'entrée historique du paquet ``app.orchestration``. La logique a été
réorganisée par responsabilité :

- ``nodes.py``          → nœuds asynchrones du pipeline (sourcing, matching, ...)
- ``interview.py``      → helpers LiveKit (room name, jeton JWT)
- ``graph_builder.py``  → construction/compilation du StateGraph + singleton

Ce module réexporte les symboles publics pour conserver une compatibilité
totale avec les imports existants (``app.orchestration.graph``).
"""

from __future__ import annotations

from app.orchestration.graph_builder import (
    build_recruitment_graph,
    get_recruitment_graph,
)
from app.orchestration.nodes import (
    node_evaluation,
    node_matching,
    node_prepare_interview,
    node_reject_candidate,
    node_sourcing,
    should_interview,
)

__all__ = [
    "build_recruitment_graph",
    "get_recruitment_graph",
    "node_evaluation",
    "node_matching",
    "node_prepare_interview",
    "node_reject_candidate",
    "node_sourcing",
    "should_interview",
]

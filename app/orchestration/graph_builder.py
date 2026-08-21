"""
Construction du graphe LangGraph du pipeline de recrutement.

Extrait de ``app/orchestration/graph.py`` : définition des nœuds, arêtes et
routeur conditionnel du StateGraph, plus le singleton compilé.
"""

from __future__ import annotations

import logging
from typing import Optional

from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.orchestration.nodes import (
    node_evaluation,
    node_matching,
    node_prepare_interview,
    node_reject_candidate,
    node_sourcing,
    should_interview,
)
from app.orchestration.state import RecruitmentState

logger = logging.getLogger("smartrecrut-orchestrator")


def build_recruitment_graph() -> CompiledStateGraph:
    """
    Construit et retourne le StateGraph compilé du pipeline de recrutement.

    Nœuds :
      node_sourcing          → extraction PDF, MongoDB, ChromaDB
      node_matching          → similarité hybride CV ↔ JD
      should_interview       → routeur conditionnel
      node_prepare_interview → salle LiveKit + jeton
      node_reject_candidate  → rejet + persistance
      node_evaluation        → inférence NLP/ML + rapport final
    """
    workflow = StateGraph(RecruitmentState)

    workflow.add_node("node_sourcing", node_sourcing)
    workflow.add_node("node_matching", node_matching)
    workflow.add_node("node_prepare_interview", node_prepare_interview)
    workflow.add_node("node_reject_candidate", node_reject_candidate)
    workflow.add_node("node_evaluation", node_evaluation)

    workflow.set_entry_point("node_sourcing")
    workflow.add_edge("node_sourcing", "node_matching")

    workflow.add_conditional_edges(
        "node_matching",
        should_interview,
        {
            "node_prepare_interview": "node_prepare_interview",
            "node_reject_candidate": "node_reject_candidate",
        },
    )

    workflow.add_edge("node_reject_candidate", END)
    workflow.add_edge("node_prepare_interview", END)
    workflow.add_edge("node_evaluation", END)

    compiled = workflow.compile()
    logger.info("Graphe d'orchestration compilé avec succès (6 nœuds).")
    return compiled


_recruitment_graph: Optional[CompiledStateGraph] = None


def get_recruitment_graph() -> CompiledStateGraph:
    """Retourne le singleton du graphe compilé (instanciation lazy)."""
    global _recruitment_graph
    if _recruitment_graph is None:
        _recruitment_graph = build_recruitment_graph()
    return _recruitment_graph

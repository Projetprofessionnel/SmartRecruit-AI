"""
Package API REST du pipeline d'orchestration.

Expose le endpoint POST /orchestrator/run-pipeline qui déclenche
le graphe LangGraph complet (sourcing → matching → entretien → évaluation).
"""

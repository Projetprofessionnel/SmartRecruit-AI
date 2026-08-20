# Correctifs à appliquer

1. `app/agents/evaluation_agent.py` — garde idempotence → verrou atomique porté par la tâche
2. `app/api/main.py` — retirer le marquage in_progress précoce de evaluate_background et _trigger_evaluation_if_needed
3. `app/api/main.py` — end_interview : marquer INTERVIEW_COMPLETED avant le déclenchement
4. `app/api/main.py` — payload SSE node_prepare_interview : ajouter `nom`
5. `frontend/src/components/LangGraphVisualizer.jsx` — logs salon avec le nom du participant

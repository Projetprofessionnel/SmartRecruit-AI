"""Point d'entrée du worker LiveKit Agent (Vocal).

Le module est exécuté via ``python -m entrypoints.worker start`` (Dockerfile
et docker-compose). Les fonctions ``entrypoint`` et ``prewarm`` sont importées
depuis ``entrypoints.worker.agent`` : LiveKit Agents les sérialise pour ses
sous-processus multiprocessing ; picklées depuis ``__main__``, elles seraient
irrésolvables côté enfant (AttributeError: Can't get attribute 'prewarm').
"""

from __future__ import annotations

from livekit.agents import WorkerOptions, cli

from entrypoints.worker.agent import entrypoint, prewarm


def main() -> None:
    # Timeouts de shutdown augmentés (correctif rapidité) :
    #   - drain_timeout          : délai accordé au worker pour terminer les
    #     jobs en cours avant de réclamer de nouveaux jobs (défaut 15s).
    #   - session_end_timeout    : délai accordé aux callbacks de fin de
    #     session (shutdown) — la notification HTTP de l'évaluation doit
    #     avoir le temps de partir vers l'orchestrator.
    #   - shutdown_process_timeout: arrêt du processus worker.
    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
            prewarm_fnc=prewarm,
            agent_name="SmartRecruitAI",
            drain_timeout=120,
            session_end_timeout=60.0,
            shutdown_process_timeout=90.0,
        )
    )


if __name__ == "__main__":
    main()

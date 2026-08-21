"""
Module d'évaluation RAG Few-Shot des entretiens.

Délègue à l'agent d'évaluation RAG Few-Shot (app/agents/evaluation_agent.py)
qui utilise ChromaDB pour la recherche sémantique de cas étalonnés et le LLM
pour l'évaluation comparative (Few-Shot prompting).

Contrat :
- 100% asynchrone ;
- signatures backward-compatibles avec l'ancien module ;
- ``evaluate_interaction_background`` reste disponible pour les appels
  existants sans modification du code appelant.
"""

from __future__ import annotations

import asyncio
from typing import Any, Optional

from app.agents.evaluation_agent import evaluate_interview


async def evaluate_interaction_async(
    *,
    participant_identity: str,
    transcript: str,
) -> Optional[str]:
    """
    Évalue un entretien via l'approche RAG Few-Shot avec ChromaDB.

    Délègue à ``app.agents.evaluation_agent.evaluate_interview``.

    Args:
        participant_identity: Identifiant du candidat (email ou nom).
        transcript: Transcription textuelle complète de l'entretien LiveKit.

    Returns:
        L'ID de l'évaluation créée, ou ``None`` si échec.
    """
    return await evaluate_interview(
        transcript=transcript,
        participant_identity=participant_identity,
    )


def evaluate_interaction_background(
    *,
    participant_identity: str,
    transcript: str,
    background_tasks: Any = None,
) -> None:
    """
    Déclenche l'évaluation RAG Few-Shot en arrière-plan.

    Même signature que l'ancienne fonction, même comportement. Ne bloque
    jamais le flux vocal principal (STT/LLM/TTS).

    Args:
        participant_identity: Identifiant du candidat.
        transcript: Transcription complète.
        background_tasks: FastAPI BackgroundTasks ou None.
    """
    if background_tasks is not None:
        background_tasks.add_task(
            evaluate_interaction_async,
            participant_identity=participant_identity,
            transcript=transcript,
        )
        return

    asyncio.create_task(
        evaluate_interaction_async(
            participant_identity=participant_identity,
            transcript=transcript,
        )
    )

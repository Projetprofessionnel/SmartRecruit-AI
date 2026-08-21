"""
État global du pipeline d'orchestration.

Extrait de ``app/api/main.py`` pour isoler la gestion de la concurrence
(mémoire partagée du processus API) et rester testable indépendamment.
"""

from __future__ import annotations

import asyncio
from typing import Set

_running_pipeline: Set[str] = set()
_running_lock = asyncio.Lock()
_pipeline_interrupted: bool = False


async def is_pipeline_running(candidat_id: str) -> bool:
    """Vérifie si le pipeline est actif pour un candidat donné."""
    async with _running_lock:
        return candidat_id in _running_pipeline


async def mark_pipeline_start(candidat_id: str) -> None:
    """Marque le pipeline comme actif et réinitialise l'interruption."""
    global _pipeline_interrupted
    async with _running_lock:
        _running_pipeline.add(candidat_id)
        _pipeline_interrupted = False


async def mark_pipeline_end(candidat_id: str) -> None:
    """Libère le marqueur d'activité du pipeline."""
    async with _running_lock:
        _running_pipeline.discard(candidat_id)


async def interrupt_pipeline() -> None:
    """
    Marque le pipeline comme interrompu et vide la liste des runs actifs.

    Peut être appelée depuis n'importe où (bouton d'arrêt d'urgence,
    test, maintenance) sans dépendre du routeur HTTP.
    """
    global _pipeline_interrupted
    _pipeline_interrupted = True
    async with _running_lock:
        _running_pipeline.clear()


def is_pipeline_interrupted_sync() -> bool:
    """Indique si le pipeline batch a été interrompu (lecture synchrone).

    Accessible depuis un générateur asynchrone (SSE) sans attendre un
    verrou : l'état est un simple flag booléen partagé du processus.
    """
    return _pipeline_interrupted


def set_pipeline_interrupted(interrupted: bool) -> None:
    """Force l'état d'interruption du pipeline batch (écriture synchrone)."""
    global _pipeline_interrupted
    _pipeline_interrupted = interrupted


async def any_pipeline_running() -> bool:
    """
    Indique si le pipeline global est encore actif.

    Le pipeline est considéré actif si :
      1. Un run batch SSE est en cours (mémoire) ;
      2. OU s'il reste des candidats shortlistés en attente d'entretien
         (READY_FOR_INTERVIEW) ou dont l'entretien est terminé mais pas
         encore évalué (INTERVIEW_COMPLETED).

    Le pipeline ne s'arrête donc qu'une fois que TOUS les candidats
    shortlistés ont été évalués (EVALUATED) ou rejetés.
    """
    async with _running_lock:
        if len(_running_pipeline) > 0 and not _pipeline_interrupted:
            return True

    try:
        from app.config.database import get_database

        db = get_database()
        pending_count = await db.candidats.count_documents(
            {
                "decision_status": {
                    "$in": ["READY_FOR_INTERVIEW", "INTERVIEW_COMPLETED"],
                }
            }
        )
        return pending_count > 0
    except Exception:
        return False

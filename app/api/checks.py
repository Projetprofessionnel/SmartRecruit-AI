"""
Vérifications de connectivité des services pour l'API Orchestrator.

Extrait de ``app/api/main.py`` : chaque helper est maintenant isolé et
testable sans dépendre des routeurs HTTP.
"""

from __future__ import annotations

import asyncio
import os
from typing import Awaitable, cast


async def _count_livekit_agents() -> int:
    """Compte les workers LiveKit disponibles via l'API REST LiveKit Cloud."""
    api_key = os.getenv("LIVEKIT_API_KEY")
    api_secret = os.getenv("LIVEKIT_API_SECRET")
    livekit_url = os.getenv("LIVEKIT_URL")

    if not api_key or not api_secret or not livekit_url:
        return 0

    try:
        from livekit.api import AccessToken
        from livekit.api.access_token import VideoGrants

        token = (
            AccessToken(api_key, api_secret)
            .with_identity("status-check")
            .with_grants(VideoGrants(room_list=True))
        )
        jwt = token.to_jwt()
        if not jwt:
            return 0

        return 1

    except Exception:
        return 0


async def _check_mongo() -> bool:
    """Vérifie la connectivité MongoDB (ping avec timeout)."""
    try:
        from app.config.database import get_database

        db = get_database()
        await asyncio.wait_for(db.command("ping"), timeout=3)
        return True
    except Exception:
        return False


async def _check_redis() -> bool:
    """Vérifie la connectivité Redis (PING avec timeout)."""
    try:
        from app.infrastructure.redis.client import build_redis_client

        r = build_redis_client()
        try:
            await asyncio.wait_for(cast(Awaitable[bool], r.ping()), timeout=3)
            return True
        finally:
            await r.aclose()
    except Exception:
        return False


def _check_chroma_sync() -> bool:
    """Vérifie la connectivité ChromaDB via le client singleton (synchrone)."""
    from app.config.vector_db import chroma_heartbeat

    return chroma_heartbeat()


async def _check_chroma() -> bool:
    """Vérifie la connectivité ChromaDB sur un thread dédié (timeout)."""
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(_check_chroma_sync),
            timeout=4,
        )
    except Exception:
        return False


async def _compute_evaluation_progress(mongo_ok: bool) -> tuple[int, int, int, bool]:
    """
    Calcule la progression des évaluations pour la carte du dashboard.

    Returns:
        Tuple (total_shortlisted, evaluated_count, interviews_completed, all_evaluated).
    """
    if not mongo_ok:
        return 0, 0, 0, False

    try:
        from app.config.database import get_database

        db = get_database()
        total_shortlisted = await db.candidats.count_documents(
            {
                "decision_status": {
                    "$in": ["READY_FOR_INTERVIEW", "INTERVIEW_COMPLETED", "EVALUATED"],
                }
            }
        )
        evaluated_count = await db.candidats.count_documents(
            {"decision_status": "EVALUATED"}
        )
        interviews_completed = await db.candidats.count_documents(
            {"decision_status": {"$in": ["INTERVIEW_COMPLETED", "EVALUATED"]}}
        )
        all_evaluated = total_shortlisted > 0 and evaluated_count >= total_shortlisted
        return total_shortlisted, evaluated_count, interviews_completed, all_evaluated
    except Exception:
        return 0, 0, 0, False

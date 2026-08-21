"""
Helpers LiveKit pour la préparation d'un entretien.

Extraits de ``app/orchestration/graph.py`` : génération du nom de room
déterministe et du jeton JWT LiveKit du participant.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

logger = logging.getLogger("smartrecrut-orchestrator")


def make_room_name(candidat_id: str, suffix: str = "interview") -> str:
    """Génère un nom de salle LiveKit unique et déterministe pour le candidat."""
    short_id = candidat_id.replace("-", "")[:12]
    return f"recrut-{short_id}-{suffix}"


def generate_livekit_token(
    identity: str,
    room_name: str,
    participant_name: str,
) -> Optional[str]:
    """
    Génère un jeton JWT LiveKit pour le participant.

    Inclut un RoomAgentDispatch pour que le worker 'SmartRecruitAI' rejoigne
    automatiquement la room et commence l'entretien.

    Returns:
        Le jeton JWT, ou ``None`` si les variables d'environnement LiveKit
        sont absentes.
    """
    api_key = os.getenv("LIVEKIT_API_KEY")
    api_secret = os.getenv("LIVEKIT_API_SECRET")

    if not api_key or not api_secret:
        logger.warning("LiveKit non configuré (LIVEKIT_API_KEY/SECRET manquants).")
        return None

    try:
        from livekit.api import AccessToken
        from livekit.api.access_token import VideoGrants

        token = (
            AccessToken(api_key, api_secret)
            .with_identity(identity)
            .with_name(participant_name)
            .with_grants(
                VideoGrants(
                    room_join=True,
                    room=room_name,
                    can_publish=True,
                    can_subscribe=True,
                )
            )
        )
        jwt = token.to_jwt()
        logger.info("Jeton LiveKit généré pour %s dans %s", identity, room_name)
        return jwt
    except Exception as e:
        logger.error("Échec génération jeton LiveKit : %s", str(e))
        return None

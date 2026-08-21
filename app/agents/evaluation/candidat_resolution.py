"""
Résolution des identifiants candidat vers le document MongoDB.

Extrait de l'ancien ``app/agents/evaluation_agent.py`` pour isoler la
logique multi-format de résolution (ObjectId, uuid, email, room_name,
préfixes hex) utilisée par l'API, le worker et le nœud d'évaluation.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Optional

from app.config.database import get_database

logger = logging.getLogger("smartrecrut-ai-agent")

_HEX_CHARS = set("0123456789abcdefABCDEF")


async def resolve_candidat_doc(identity: str) -> Optional[dict[str, Any]]:
    """
    Résout un identifiant candidat (ObjectId, uuid, email, room ou préfixe)
    vers le document MongoDB.

    Returns:
        Le document candidat, ou ``None`` si introuvable.
    """
    if not identity or not identity.strip():
        return None

    db = get_database()
    from bson import ObjectId

    identity = identity.strip()

    # 0) room_name exact : le doc shortlisté porte livekit_room "recrut-XXXX-interview".
    if identity.startswith("recrut-") and identity.endswith("-interview"):
        doc = await db.candidats.find_one({"livekit_room": identity})
        if doc is not None:
            return doc

    # 0b) Préfixe hex du room_name converti en room_name complet.
    if len(identity) >= 6 and all(c in _HEX_CHARS for c in identity):
        room_candidate = f"recrut-{identity}-interview"
        doc = await db.candidats.find_one({"livekit_room": room_candidate})
        if doc is not None:
            return doc

    # 1) ObjectId complet.
    if ObjectId.is_valid(identity):
        doc = await db.candidats.find_one({"_id": ObjectId(identity)})
        if doc is not None:
            return doc

    # 2) Préfixe ObjectId (room tronqué à 12 hex).
    if len(identity) >= 6 and all(c in _HEX_CHARS for c in identity):
        try:
            cursor = db.candidats.find(
                {
                    "$expr": {
                        "$regexMatch": {
                            "input": {"$toString": "$_id"},
                            "pattern": f"^{re.escape(identity)}",
                        }
                    }
                }
            ).limit(1)
            docs = [d async for d in cursor]
            if docs:
                return docs[0]
        except Exception as e:
            logger.debug("Recherche par préfixe ObjectId échouée pour %s: %s", identity, str(e))

    # 2b) Préfixe uuid (12 premiers hex, tiret accepté après le 8e caractère).
    if len(identity) >= 12 and all(c in _HEX_CHARS for c in identity):
        try:
            uuid_pattern = f"^{re.escape(identity[:8])}\\-?{re.escape(identity[8:12])}"
            cursor = db.candidats.find(
                {"uuid": {"$regex": uuid_pattern, "$options": "i"}}
            ).limit(1)
            docs = [d async for d in cursor]
            if docs:
                return docs[0]
        except Exception as e:
            logger.debug("Recherche par préfixe uuid échouée pour %s: %s", identity, str(e))

    # 3) uuid.
    doc = await db.candidats.find_one({"uuid": identity})
    if doc is not None:
        return doc

    # 4) email.
    doc = await db.candidats.find_one({"email": identity})
    if doc is not None:
        return doc

    return None

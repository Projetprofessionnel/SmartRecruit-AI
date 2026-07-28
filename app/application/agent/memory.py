from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

# Logger pour suivre les problèmes sans casser le worker.
logger = logging.getLogger("smartrecrut-ai-agent")

# Préfixe des clés Redis pour isoler proprement les données de mémoire.
# Exemple de clé complète :
#   interview_memory:v1:ROOM_NAME
_MEM_KEY_PREFIX = "interview_memory:v1:"

# Durée de validité des clés mémoire (TTL) en secondes.
# 24h = 86400s — suffisant pour une session d'entretien + relecture.
# Après ce délai, la clé est automatiquement supprimée par Redis.
_MEM_KEY_TTL = 86400


@dataclass
class InterviewMemoryData:
    """
    Données stockées en mémoire (côté Redis) pour reprendre un entretien.

    IMPORTANT :
    - On ne stocke pas l’audio (trop lourd).
    - On stocke seulement du texte + un index simple (question en cours).
    - Ces champs peuvent évoluer, mais on garde une structure stable (v1).
    """

    room_name: str
    current_question_index: int = 0
    messages: list[dict[str, Any]] | None = None


class InterviewMemory:
    """
    Couche de persistance (texte) utilisée par l’agent recruteur.

    Contrat utilisé :
    - InterviewMemory.load(room_name) -> InterviewMemoryData
    - InterviewMemory.save(data) -> persiste dans Redis

    Robustesse :
    - Si Redis ne répond pas, les erreurs sont loggées ailleurs.
    - Ce module ne fait pas de retry agressif : on préfère rester réactif.
    """

    def __init__(self, redis_client: Any):
        # redis_client doit être un client redis.asyncio compatible.
        # (fourni par app/config/redis_client.py)
        self._redis = redis_client

    def _key(self, room_name: str) -> str:
        # Construit la clé Redis liée au room_name.
        return _MEM_KEY_PREFIX + room_name

    async def load(self, room_name: str) -> InterviewMemoryData:
        """
        Charge la mémoire d'entretien d'un room_name.

        Comportement :
        - Si clé absente => retourne une structure vide par défaut.
        - Si JSON invalide => retourne vide (et on log l’erreur).
        """
        key = self._key(room_name)

        try:
            raw = await self._redis.get(key)
        except Exception as e:
            logger.error("Redis load failed key=%s err=%s", key, str(e))
            return InterviewMemoryData(room_name=room_name)

        # Rien dans Redis
        if not raw:
            return InterviewMemoryData(room_name=room_name)

        # JSON -> structure
        try:
            payload = json.loads(raw)
            return InterviewMemoryData(
                room_name=room_name,
                current_question_index=int(payload.get("current_question_index", 0)),
                messages=payload.get("messages") or [],
            )
        except Exception as e:
            logger.error("Redis payload parse failed key=%s err=%s", key, str(e))
            return InterviewMemoryData(room_name=room_name)

    async def save(self, data: InterviewMemoryData) -> None:
        """
        Sauvegarde la mémoire d'entretien dans Redis.

        Note :
        - On sérialise en JSON.
        - Si Redis échoue => on log et on laisse le worker continuer.
        """
        key = self._key(data.room_name)

        payload = {
            "current_question_index": data.current_question_index,
            "messages": data.messages or [],
        }

        try:
            # On utilise SET avec EX (TTL) pour que Redis expire automatiquement
            # la clé après _MEM_KEY_TTL secondes. Le TTL est réinitialisé à
            # chaque save(), ce qui est correct : tant que l'entretien est actif,
            # la clé reste valide.
            await self._redis.set(key, json.dumps(payload), ex=_MEM_KEY_TTL)
        except Exception as e:
            logger.error("Redis save failed key=%s err=%s", key, str(e))

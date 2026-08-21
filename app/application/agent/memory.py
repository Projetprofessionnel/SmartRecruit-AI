"""
Persistance mémoire des entretiens dans Redis.

Le contrat est le suivant :
- ``InterviewMemory.load(room_name)`` -> ``InterviewMemoryData``
- ``InterviewMemory.save(data)`` -> persiste dans Redis

Seul du texte et un index de question sont stockés (jamais l'audio).
La clé Redis suit le format ``interview_memory:v1:ROOM_NAME`` avec un TTL de
24h, réinitialisé à chaque sauvegarde.
"""

from __future__ import annotations

import ast
import json
import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger("smartrecrut-ai-agent")

# Préfixe des clés Redis pour isoler proprement les données de mémoire.
_MEM_KEY_PREFIX = "interview_memory:v1:"

# Durée de validité des clés mémoire (TTL) en secondes (24h).
_MEM_KEY_TTL = 86400


@dataclass
class InterviewMemoryData:
    """
    Données stockées en mémoire (côté Redis) pour reprendre un entretien.

    On ne stocke pas l'audio ; uniquement du texte et un index de question
    courante. La structure est stable (v1).
    """

    room_name: str
    current_question_index: int = 0
    messages: list[dict[str, Any]] | None = None


def _normalize_message_content(content: Any) -> str:
    """
    Normalise le contenu d'un message mémoire.

    Certains messages Redis peuvent contenir la représentation Python d'une
    liste de blocs LiveKit (ex: ``"['Bonjour monsieur.']"``), ce qui polluait
    la transcription d'évaluation et le prompt LLM. Cette fonction concatène
    les textes des listes et répare les représentations Python embarquées.
    """
    if content is None:
        return ""

    # Déjà une liste (format propre récent).
    if isinstance(content, list):
        texts: list[str] = []
        for part in content:
            if isinstance(part, dict):
                part_text = part.get("text") or part.get("content")
            elif isinstance(part, str):
                part_text = part
            else:
                part_text = getattr(part, "text", None) or getattr(part, "content", None)
            if part_text is not None:
                texts.append(str(part_text))
        return "".join(texts).strip()

    # Chaîne : tente le parse si elle ressemble à une liste Python/JSON.
    if isinstance(content, str):
        stripped = content.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                parsed = ast.literal_eval(stripped)
            except (ValueError, SyntaxError):
                parsed = None
            if isinstance(parsed, list):
                texts = [str(p) for p in parsed if p is not None]
                return "".join(texts).strip()
        return content.strip()

    return str(content).strip()


class InterviewMemory:
    """
    Couche de persistance texte utilisée par l'agent recruteur.

    Robustesse : si Redis ne répond pas, les erreurs sont loggées et le
    worker continue ; aucun retry agressif.
    """

    def __init__(self, redis_client: Any) -> None:
        # redis_client doit être un client redis.asyncio compatible.
        self._redis = redis_client

    def _key(self, room_name: str) -> str:
        """Construit la clé Redis liée au room_name."""
        return _MEM_KEY_PREFIX + room_name

    async def load(self, room_name: str) -> InterviewMemoryData:
        """
        Charge la mémoire d'entretien d'un room_name.

        - Clé absente -> structure vide par défaut.
        - JSON invalide -> structure vide (erreur loggée).
        """
        key = self._key(room_name)

        try:
            raw = await self._redis.get(key)
        except Exception as e:
            logger.error("Redis load failed key=%s err=%s", key, str(e))
            return InterviewMemoryData(room_name=room_name)

        if not raw:
            return InterviewMemoryData(room_name=room_name)

        try:
            payload = json.loads(raw)
            messages = payload.get("messages") or []
            # Normalise le contenu des messages pour réparer les anciennes
            # clés contenant des représentations Python de listes.
            if isinstance(messages, list):
                normalized_messages: list[dict[str, Any]] = []
                for msg in messages:
                    if isinstance(msg, dict):
                        cleaned = dict(msg)
                        cleaned["content"] = _normalize_message_content(msg.get("content"))
                        normalized_messages.append(cleaned)
                    else:
                        normalized_messages.append(msg)  # type: ignore[arg-type]
                messages = normalized_messages
            return InterviewMemoryData(
                room_name=room_name,
                current_question_index=int(payload.get("current_question_index", 0)),
                messages=messages,
            )
        except Exception as e:
            logger.error("Redis payload parse failed key=%s err=%s", key, str(e))
            return InterviewMemoryData(room_name=room_name)

    async def save(self, data: InterviewMemoryData) -> None:
        """
        Sauvegarde la mémoire d'entretien dans Redis (JSON + TTL).

        Si Redis échoue, l'erreur est loggée et le worker continue.
        """
        key = self._key(data.room_name)

        payload = {
            "current_question_index": data.current_question_index,
            "messages": data.messages or [],
        }

        try:
            # SET avec EX : TTL réinitialisé à chaque save(), la clé reste
            # valide tant que l'entretien est actif.
            await self._redis.set(key, json.dumps(payload), ex=_MEM_KEY_TTL)
        except Exception as e:
            logger.error("Redis save failed key=%s err=%s", key, str(e))

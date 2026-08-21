"""
Persistance de la conversation LiveKit dans Redis.

Extrait de l'ancien ``entrypoints/worker.py`` : le handler
``conversation_item_added`` normalise le contenu des blocs LiveKit
(ChatContentPart), met à jour la mémoire en mémoire et la sauvegarde dans
Redis avec une limite de messages (anti-croissance infinie).
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

logger = logging.getLogger("SmartRecruitAI")

# Limite mémoire Redis : évite une croissance infinie des messages.
MAX_MESSAGES = 120


def _extract_content_text(content: Any) -> str:
    """
    Extrait le texte d'un ConversationItem LiveKit.

    Le contenu d'un ConversationItem est généralement une LISTE de blocs
    (ChatContentPart) — ex. [ChatContentPart(text="...")] — ou une liste de
    dicts {"text": ...}. ``str(content)`` produisait "['Bonjour monsieur.']"
    (représentation Python de la liste), ce qui polluait la transcription
    Redis et donc l'évaluation. On extrait désormais le texte des blocs
    proprement.
    """
    if isinstance(content, list):
        texts: list[str] = []
        for part in content:
            part_text = None
            if isinstance(part, dict):
                part_text = part.get("text") or part.get("content")
            elif hasattr(part, "text"):
                part_text = getattr(part, "text", None)
            elif hasattr(part, "content"):
                part_text = getattr(part, "content", None)
            elif isinstance(part, str):
                part_text = part
            if part_text is not None:
                texts.append(str(part_text))
        return "".join(texts).strip()
    if isinstance(content, str):
        return content.strip()
    return (str(content) if content is not None else "").strip()


def _normalize_role(role: Any) -> str:
    """Normalise le rôle LiveKit vers 'agent' ou 'interlocuteur'."""
    normalized_role = str(role).lower() if role is not None else "interlocuteur"
    if normalized_role in {"user", "interlocuteur", "candidate"}:
        return "interlocuteur"
    if normalized_role in {"assistant", "agent"}:
        return "agent"
    return normalized_role


async def persist_conversation_item(event: Any, ctx: Any) -> None:
    """
    Sauvegarde un item de conversation dans la mémoire Redis.

    Appelé par le handler ``conversation_item_added`` de l'AgentSession.
    Ne lève jamais d'exception : les erreurs Redis sont loggées et le
    worker continue (robustesse du flux vocal).
    """
    mem_data = ctx.proc.userdata.get("interview_memory")
    mem_repo = ctx.proc.userdata.get("interview_memory_repo")
    if mem_data is None:
        return

    item = getattr(event, "item", None)
    if item is None:
        return

    role = getattr(item, "role", None)
    content = getattr(item, "content", None)
    if role is None and content is None:
        return

    content_str = _extract_content_text(content)
    if not content_str:
        return

    normalized_role = _normalize_role(role)

    if getattr(mem_data, "messages", None) is None:
        mem_data.messages = []
    mem_data.messages.append({"role": normalized_role, "content": content_str})

    if normalized_role == "agent":
        idx = int(getattr(mem_data, "current_question_index", 0))
        mem_data.current_question_index = idx + 1

    # Limite mémoire Redis : évite une croissance infinie des messages.
    if len(mem_data.messages) > MAX_MESSAGES:
        mem_data.messages = mem_data.messages[-MAX_MESSAGES:]

    if mem_repo is not None:
        try:
            await mem_repo.save(mem_data)
        except Exception as e:
            logger.error(
                "Redis save failed key=%s err=%s",
                f"interview_memory:v1:{ctx.room.name}",
                str(e),
            )


def on_conversation_item_added_factory(ctx: Any):
    """Fabrique le callback ``conversation_item_added`` pour une session."""
    def _handler(event: Any) -> None:
        asyncio.create_task(persist_conversation_item(event, ctx))

    return _handler

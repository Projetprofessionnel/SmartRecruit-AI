"""
Fournisseur LLM Gemini pour l'agent d'évaluation RAG Few-Shot.

Fait suite au précédent LLM OpenAI pour l'évaluateur et s'appuie sur le SDK
officiel ``google-genai`` (déjà utilisé par le sourcing agent pour
l'extraction structurée des CV).

Modèle par défaut : ``gemini-3.5-flash``, surchargeable via la variable
d'environnement ``GEMINI_EVAL_MODEL``.

Contrat :
- ``build_evaluation_llm()`` -> ``GeminiLLM``
- ``GeminiLLM.generate(*, system_prompt, user_prompt)`` -> ``str`` (asynchrone)

Le SDK google-genai (>= 1.3.0) recommande ``Chat.send_message`` plutôt que
``Models.generate_content``. Une session Chat avec un historique vide
équivaut à un appel one-shot, en conformité avec cette recommandation.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from typing import Optional, cast

from google import genai  # type: ignore[import]
from google.genai import client as genai_client  # type: ignore[import]
from google.genai import types  # type: ignore[import]

logger = logging.getLogger("smartrecrut-ai-agent")

# Modèle d'évaluation (Gemini Flash) — configurable via env.
GEMINI_EVAL_MODEL = os.getenv("GEMINI_EVAL_MODEL", "gemini-3.5-flash")

# Température basse pour une notation cohérente et reproductible.
GEMINI_EVAL_TEMPERATURE = float(os.getenv("GEMINI_EVAL_TEMPERATURE", "0.2"))

# Nombre maximal de tentatives par appel en cas d'erreur 429.
GEMINI_EVAL_MAX_RETRIES = int(os.getenv("GEMINI_EVAL_MAX_RETRIES", "3"))

# Singleton du client async Gemini.
_ASYNC_CLIENT: Optional[genai_client.AsyncClient] = None


def _get_async_client() -> genai_client.AsyncClient:
    """
    Retourne le client async Gemini singleton, créé une seule fois.

    Raises:
        RuntimeError: si ``GOOGLE_API_KEY`` n'est pas définie.
    """
    global _ASYNC_CLIENT
    if _ASYNC_CLIENT is None:
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GOOGLE_API_KEY non définie — Gemini est indisponible "
                "pour l'évaluation RAG Few-Shot."
            )
        # `genai.AsyncClient` n'existe pas au niveau du package racine ; le
        # SDK expose le client asynchrone via `Client.aio`.
        _ASYNC_CLIENT = cast(
            genai_client.AsyncClient,
            genai.Client(api_key=api_key).aio,
        )
        logger.info(
            "Client Gemini async initialisé pour l'évaluation (modèle=%s).",
            GEMINI_EVAL_MODEL,
        )
    return _ASYNC_CLIENT


class GeminiLLM:
    """
    Interface de génération de texte pour l'agent d'évaluation.

    Encapsule le SDK google-genai (AsyncClient) derrière une méthode
    unique ``generate()``.
    """

    def __init__(
        self,
        model: str = GEMINI_EVAL_MODEL,
        temperature: float = GEMINI_EVAL_TEMPERATURE,
    ) -> None:
        self._model = model
        self._temperature = temperature

    async def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """
        Génère une réponse texte via Gemini Flash.

        Args:
            system_prompt: Instructions système (barème, format de sortie).
            user_prompt: Contenu utilisateur (question, réponse, contexte Few-Shot).

        Returns:
            La réponse texte brute (JSON attendu).

        Raises:
            RuntimeError: si ``GOOGLE_API_KEY`` est absente.
            Exception: si l'appel Gemini échoue (propagée à l'appelant).
        """
        client = _get_async_client()

        contents = f"{system_prompt}\n\n{user_prompt}"

        config = types.GenerateContentConfig(  # type: ignore[call-arg]
            response_mime_type="application/json",
            temperature=self._temperature,
        )

        # Session Chat one-shot, recréée à chaque tentative pour repartir
        # d'un historique propre en cas de retry.
        chat = client.chats.create(
            model=self._model,
            config=config,
        )

        last_error: Optional[Exception] = None
        retry_delay = 8.0

        for attempt in range(1, GEMINI_EVAL_MAX_RETRIES + 1):
            try:
                response = await chat.send_message(contents)
                text = getattr(response, "text", None) or ""
                if not text:
                    logger.warning(
                        "Gemini a retourné une réponse vide (modèle=%s).",
                        self._model,
                    )
                return text
            except Exception as e:
                last_error = e
                err_text = str(e)
                is_quota = "429" in err_text and "RESOURCE_EXHAUSTED" in err_text
                if not is_quota or attempt == GEMINI_EVAL_MAX_RETRIES:
                    break

                parsed_delay = self._extract_retry_delay(err_text)
                wait = min(max(parsed_delay or retry_delay, 2.0), 65.0)
                logger.warning(
                    "Gemini 429 (quota) — tentative %d/%d, nouvel essai dans %.0fs "
                    "(modèle=%s).",
                    attempt, GEMINI_EVAL_MAX_RETRIES, wait, self._model,
                )
                await asyncio.sleep(wait)

        logger.error(
            "Appel Gemini échoué (modèle=%s): %s",
            self._model,
            str(last_error)[:300] if last_error is not None else "inconnue",
        )
        raise last_error if last_error is not None else RuntimeError("Gemini call failed")

    @staticmethod
    def _extract_retry_delay(err_text: str) -> Optional[float]:
        """
        Extrait le délai conseillé par Google depuis un message d'erreur 429.

        Formats reconnus : "Please retry in 35s" ou "retryDelay": "35s".
        """
        match = re.search(r"retry in ([\d.]+)s", err_text)
        if match:
            try:
                return float(match.group(1))
            except ValueError:
                return None
        match = re.search(r'"retryDelay"\s*:\s*"?([\d.]+)s?"?', err_text)
        if match:
            try:
                return float(match.group(1))
            except ValueError:
                return None
        return None


def build_evaluation_llm() -> GeminiLLM:
    """
    Fabrique le LLM d'évaluation RAG Few-Shot.

    Modèle : Gemini Flash, configurable via ``GEMINI_EVAL_MODEL``.
    """
    return GeminiLLM()

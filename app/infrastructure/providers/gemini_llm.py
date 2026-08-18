"""
Fournisseur LLM Gemini pour l'agent d'évaluation RAG Few-Shot.

Remplace le précédent LLM OpenAI (`gpt-5.3-chat-latest`) de l'évaluateur
par **Gemini 3.1 Pro Preview** via le SDK officiel `google-genai`
(déjà utilisé par le sourcing agent pour l'extraction structurée des CV).

Modèle par défaut : `gemini-3.1-pro-preview`
Override possible via la variable d'environnement `GEMINI_EVAL_MODEL`.

Contrat :
- `build_evaluation_llm() -> GeminiLLM`
- `GeminiLLM.generate(*, system_prompt, user_prompt) -> str` (asynchrone)
"""

from __future__ import annotations

import logging
import os
from typing import Optional, cast

from google import genai  # type: ignore[import]
from google.genai import client as genai_client  # type: ignore[import]
from google.genai import types  # type: ignore[import]

logger = logging.getLogger("smartrecrut-ai-agent")

# Modèle d'évaluation (Gemini 3.1 Pro Preview) — configurable via env.
GEMINI_EVAL_MODEL = os.getenv("GEMINI_EVAL_MODEL", "gemini-3.1-pro-preview")

# Température basse pour une notation cohérente et reproductible.
GEMINI_EVAL_TEMPERATURE = float(os.getenv("GEMINI_EVAL_TEMPERATURE", "0.2"))


# ---------------------------------------------------------------------------
# Singleton du client async Gemini
# ---------------------------------------------------------------------------

_ASYNC_CLIENT: Optional[genai_client.AsyncClient] = None


def _get_async_client() -> genai_client.AsyncClient:
    global _ASYNC_CLIENT
    if _ASYNC_CLIENT is None:
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GOOGLE_API_KEY non définie — Gemini est indisponible "
                "pour l'évaluation RAG Few-Shot."
            )
        # NB: `genai.AsyncClient` n'existe PAS au niveau du package racine
        # (erreur "module 'google.genai' has no attribute 'AsyncClient'").
        # Le SDK google-genai expose le client asynchrone via `Client.aio`:
        #   genai.Client(api_key=...).aio
        _ASYNC_CLIENT = cast(
            genai_client.AsyncClient,
            genai.Client(api_key=api_key).aio,
        )
        logger.info(
            "Client Gemini async initialisé pour l'évaluation (modèle=%s).",
            GEMINI_EVAL_MODEL,
        )
    return _ASYNC_CLIENT


# ---------------------------------------------------------------------------
# Interface LLM d'évaluation
# ---------------------------------------------------------------------------

class GeminiLLM:
    """
    Interface de génération de texte pour l'agent d'évaluation.

    Encapsule le SDK google-genai (AsyncClient) derrière une méthode
    unique `generate()` — remplace l'ancien `llm.chat(chat_ctx=...)`
    du plugin LiveKit OpenAI.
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
        Génère une réponse texte via Gemini 3.1 Pro Preview.

        Args:
            system_prompt: Instructions système (barème, format de sortie).
            user_prompt: Contenu utilisateur (question, réponse, contexte Few-Shot).

        Returns:
            La réponse texte brute (JSON attendu).

        Raises:
            RuntimeError si GOOGLE_API_KEY est absente.
            Exception si l'appel Gemini échoue (propagée à l'appelant).
        """
        client = _get_async_client()

        contents = f"{system_prompt}\n\n{user_prompt}"

        # type: ignore — Pylance ne résout pas google.genai.types dans
        # l'environnement de l'éditeur (même pattern que sourcing_agent.py).
        # Le SDK google-genai accepte bien ces deux kwargs à l'exécution.
        config = types.GenerateContentConfig(  # type: ignore[call-arg]
            # Force une réponse JSON propre : l'évaluateur parse ensuite le
            # JSON (avec secours `_extract_json_object` côté agent).
            response_mime_type="application/json",
            temperature=self._temperature,
        )

        try:
            response = await client.models.generate_content(
                model=self._model,
                contents=contents,
                config=config,
            )
            text = getattr(response, "text", None) or ""
            if not text:
                logger.warning(
                    "Gemini a retourné une réponse vide (modèle=%s).",
                    self._model,
                )
            return text
        except Exception as e:
            logger.error(
                "Appel Gemini échoué (modèle=%s): %s",
                self._model,
                str(e)[:300],
            )
            raise


def build_evaluation_llm() -> GeminiLLM:
    """
    Fabrique le LLM d'évaluation RAG Few-Shot.

    Modèle : Gemini 3.1 Pro Preview (`gemini-3.1-pro-preview`),
    configurable via `GEMINI_EVAL_MODEL`.
    """
    return GeminiLLM()

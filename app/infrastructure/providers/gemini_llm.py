"""
Fournisseur LLM Gemini pour l'agent d'évaluation RAG Few-Shot.

Remplace le précédent LLM OpenAI (`gpt-5.3-chat-latest`) de l'évaluateur
par **Gemini 3.6 Flash** via le SDK officiel `google-genai`
(déjà utilisé par le sourcing agent pour l'extraction structurée des CV).

Modèle par défaut : `gemini-3.6-flash`
Override possible via la variable d'environnement `GEMINI_EVAL_MODEL`.

Contrat :
- `build_evaluation_llm() -> GeminiLLM`
- `GeminiLLM.generate(*, system_prompt, user_prompt) -> str` (asynchrone)

API SDK google-genai (>= 1.3.0) :
- Les appels passent par `client.aio.chats.create(model=...).send_message(...)`.
  Le SDK déconseille l'utilisation directe de `Models.generate_content` :
  « Direct use of automatic function calling (AFC) in Models.generate_content
  is not recommended. Instead, we recommend to use AFC in Chat.send_message. »
  En créant une session `Chat` (historique vide = appel one-shot), on suit la
  recommandation officielle et on supprime ce warning des logs.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Optional, cast

from google import genai  # type: ignore[import]
from google.genai import client as genai_client  # type: ignore[import]
from google.genai import types  # type: ignore[import]

logger = logging.getLogger("smartrecrut-ai-agent")

# Modèle d'évaluation (Gemini 3.6 Flash) — configurable via env.
GEMINI_EVAL_MODEL = os.getenv("GEMINI_EVAL_MODEL", "gemini-3.5-flash")

# Température basse pour une notation cohérente et reproductible.
GEMINI_EVAL_TEMPERATURE = float(os.getenv("GEMINI_EVAL_TEMPERATURE", "0.2"))

# Nombre de tentatives par appel en cas d'erreur 429 RESOURCE_EXHAUSTED.
# Google indique un délai `retryDelay` (~35 s sur le free tier) : on attend
# ce délai puis on réessaie, jusqu'à GEMINI_EVAL_MAX_RETRIES fois.
GEMINI_EVAL_MAX_RETRIES = int(os.getenv("GEMINI_EVAL_MAX_RETRIES", "3"))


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
        Génère une réponse texte via Gemini 3.6 Flash.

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

        # ── Session Chat one-shot (API recommandée par le SDK) ──
        # Le SDK google-genai déconseille `Models.generate_content` quand
        # l'Automatic Function Calling est actif : « use AFC in
        # Chat.send_message ». On crée une session `Chat` avec un historique
        # vide (= appel one-shot au premier `send_message`) : le comportement
        # est identique, mais le warning disparaît. La session est recréée à
        # chaque tentative pour repartir d'un historique propre en cas de retry.
        chat = client.chats.create(
            model=self._model,
            config=config,
        )

        # ── Retry sur quota (429 RESOURCE_EXHAUSTED) ──────────────
        # Les erreurs 429 du free tier indiquent un `retryDelay` (ex. "Please
        # retry in 35s"). Sans retry, TOUTES les questions d'un entretien sont
        # marquées non évaluées en cas de pic de charge. On attend le délai
        # retourné (borné à 65 s) puis on relance, jusqu'à MAX_RETRIES fois.
        last_error: Optional[Exception] = None
        retry_delay = 8.0  # délai de repli si Google n'en fournit pas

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

                # Extrait le délai conseillé par Google : "Please retry in 35s" / "retryDelay": "35s"
                parsed_delay = None
                try:
                    import re as _re
                    m = _re.search(r"retry in ([\d.]+)s", err_text)
                    if m:
                        parsed_delay = float(m.group(1))
                    else:
                        m = _re.search(r'"retryDelay"\s*:\s*"?([\d.]+)s?"?', err_text)
                        if m:
                            parsed_delay = float(m.group(1))
                except Exception:
                    parsed_delay = None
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


def build_evaluation_llm() -> GeminiLLM:
    """
    Fabrique le LLM d'évaluation RAG Few-Shot.

    Modèle : Gemini 3.6 Flash (`gemini-3.6-flash`),
    configurable via `GEMINI_EVAL_MODEL`.
    """
    return GeminiLLM()

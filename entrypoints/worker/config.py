"""
Configuration et chargeurs paresseux du worker LiveKit Agent (Vocal).

Extrait de l'ancien ``entrypoints/worker.py`` : les constantes, les imports
retardés (lazy) et les fabriques STT/LLM/TTS/VAD y sont centralisés pour
alléger le point d'entrée et faciliter les tests unitaires.
"""

from __future__ import annotations

import importlib
import logging
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger("SmartRecruitAI")

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------
DEFAULT_JOB_DESCRIPTION_PATH = "data/job_description.txt"
CANDIDAT_ID_METADATA_KEY = "candidat_id"

_LazyModule = Any


def lazy_import(module_path: str) -> _LazyModule:
    """Importe un module à la demande (évite les dépendances lourdes au boot)."""
    return importlib.import_module(module_path)


def load_interview_context(data_dir: str) -> Any:
    """Charge le contexte RAG statique (CV + fiche de poste)."""
    mod = lazy_import("app.infrastructure.providers.context")
    return mod.load_interview_context(data_dir=data_dir)  # type: ignore[attr-defined]


def build_candidate_context(candidat_id: str, job_description: str) -> Any:
    """Construit le contexte dynamique candidat (MongoDB + ChromaDB)."""
    mod = lazy_import("app.config.context")
    return mod.build_candidate_context(  # type: ignore[attr-defined]
        candidat_id=candidat_id,
        job_description=job_description,
    )


def get_database() -> Any:
    """Retourne la base MongoDB (lazy import pour le worker LiveKit)."""
    mod = lazy_import("app.config.database")
    return mod.get_database()  # type: ignore[attr-defined]


def get_interview_context_type() -> Any:
    """Retourne le type InterviewContext du module providers.context."""
    mod = lazy_import("app.infrastructure.providers.context")
    return mod.InterviewContext  # type: ignore[attr-defined]


def resolve_candidat_doc(identity: str) -> Any:
    """Délègue à evaluation_agent.resolve_candidat_doc (résolution ObjectId/uuid/email/préfixe)."""
    mod = lazy_import("app.agents.evaluation_agent")
    return mod.resolve_candidat_doc(identity)  # type: ignore[attr-defined]


def build_redis_client() -> Any:
    """Fabrique le client Redis asynchrone (lazy import)."""
    mod = lazy_import("app.infrastructure.redis.client")
    return mod.build_redis_client()  # type: ignore[attr-defined]


def get_interview_memory_and_data() -> tuple[Any, Any]:
    """Retourne (InterviewMemory, InterviewMemoryData) du module mémoire."""
    mod = lazy_import("app.application.agent.memory")
    return mod.InterviewMemory, mod.InterviewMemoryData  # type: ignore[attr-defined]


def build_recruteur_agent(chat_ctx: Any, interview_memory: Any, candidate_ctx: Any) -> Any:
    """Construit un RecruteurAgent avec le contexte fourni."""
    mod = lazy_import("app.application.agent.recruteur_agent")
    return mod.RecruteurAgent(  # type: ignore[attr-defined]
        chat_ctx=chat_ctx,
        interview_memory=interview_memory,
        candidate_ctx=candidate_ctx,
    )


def build_stt() -> Any:
    """Fabrique le moteur STT (Deepgram français)."""
    from livekit.agents import inference

    return inference.STT(model="deepgram/nova-3:fr")


def build_llm() -> Any:
    """Fabrique le LLM via LiveKit Cloud inference (facturation LiveKit)."""
    from livekit.agents import inference

    logger.info("LLM: utilisation de LiveKit Cloud inference (openai/gpt-5.3-chat-latest)")
    return inference.LLM(model="openai/gpt-5.3-chat-latest")


def build_tts() -> Any:
    """Fabrique le moteur TTS (Cartesia, voix française)."""
    from livekit.agents import inference

    return inference.TTS(
        model="cartesia/sonic-3",
        voice="9626c31c-bec5-4cca-baa8-f8ba9e84c8bc",
        language="fr",
    )


def build_turn_handling_kwargs() -> dict[str, Any]:
    """Retourne les kwargs de tour de parole (délègue au module dédié)."""
    from app.infrastructure.providers.turn_handling import build_turn_handling_kwargs as _build

    return _build()


def load_job_description_text() -> str:
    """
    Charge la fiche de poste en fallback (si MongoDB est vide) :
      1. data/job_description.txt (ancien chemin)
      2. Le premier PDF/TXT du dossier data/job_description/
    """
    try:
        jd_path = os.path.join(os.getcwd(), DEFAULT_JOB_DESCRIPTION_PATH)
        if os.path.isfile(jd_path):
            with open(jd_path, "r", encoding="utf-8") as f:
                return f.read().strip()
    except Exception as e:
        logger.warning("Impossible de charger la fiche de poste: %s", str(e))

    # Fallback : scanne data/job_description/ (PDF ou TXT)
    try:
        jd_dir = os.path.join(os.getcwd(), "data", "job_description")
        if os.path.isdir(jd_dir):
            candidates = sorted(os.listdir(jd_dir))
            for filename in candidates:
                if not filename.lower().endswith((".pdf", ".txt", ".md")):
                    continue
                filepath = os.path.join(jd_dir, filename)
                try:
                    if filename.lower().endswith(".pdf"):
                        from app.agents.sourcing_agent import extract_text_from_pdf

                        text = extract_text_from_pdf(Path(filepath))
                    else:
                        with open(filepath, "r", encoding="utf-8") as f:
                            text = f.read()
                    text = (text or "").strip()
                    if text:
                        logger.info(
                            "Fiche de poste chargée (fallback dossier): %s (%d car.)",
                            filename, len(text),
                        )
                        return text
                except Exception as e:
                    logger.warning("Échec lecture JD fallback %s: %s", filename, str(e))
    except Exception as e:
        logger.warning("Scan fallback data/job_description échoué: %s", str(e))

    return ""

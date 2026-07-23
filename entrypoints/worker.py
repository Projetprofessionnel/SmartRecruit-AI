"""
Point d'entrée du worker LiveKit Agent (Vocal).

Cycle de vie d'une room :
1. PREWARM : précharge embeddings, ChromaDB, MongoDB (hors chemin critique).
2. ENTRYPOINT : quand un candidat rejoint une room :
   a. Extrait le candidat_id depuis les métadonnées de la room
      ou les attributs du participant.
   b. Fallback : si absent → entretien général basé sur data/cv.pdf.
   c. Charge le contexte dynamique (MongoDB + ChromaDB → score, compétences).
   d. Charge/Restaure la mémoire Redis (historique + état session).
   e. Exécute le pipeline sourcing+matching si données dispo.
   f. Injecte le contexte dans RecruteurAgent.
   g. Démarre l'agent avec un accueil personnalisé.
3. PERSISTANCE : sauvegarde continue de la conversation dans Redis.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Optional

from dotenv import load_dotenv

from livekit.agents import (
    AgentSession,
    JobContext,
    WorkerOptions,
    cli,
)
from livekit.plugins import silero

from app.application.agent.memory import InterviewMemory, InterviewMemoryData
from app.application.agent.recruteur_agent import RecruteurAgent
from app.config.context import (
    CandidateDynamicContext,
    build_candidate_context,
    preload_embeddings_model,
    preload_chroma,
    preload_mongodb,
)
from app.infrastructure.providers.context import (
    InterviewContext,
    load_interview_context,
)
from app.infrastructure.providers.llm import build_llm
from app.infrastructure.providers.stt import build_stt
from app.infrastructure.providers.tts import build_tts
from app.infrastructure.providers.turn_handling import build_turn_handling
from app.infrastructure.redis.client import build_redis_client

# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------
load_dotenv()
logger = logging.getLogger("smartrecrut-ai-agent")

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------
DEFAULT_JOB_DESCRIPTION_PATH = "data/job_description.txt"
DEFAULT_CV_PATH = "data/cv.pdf"

# Clé utilisée dans les métadonnées de room / attributs participant
# pour identifier le candidat_id.
CANDIDAT_ID_METADATA_KEY = "candidat_id"


# ---------------------------------------------------------------------------
# Helpers : extraction du candidat_id depuis les métadonnées
# ---------------------------------------------------------------------------

def _extract_candidat_id_from_room(ctx: JobContext) -> Optional[str]:
    """
    Tente d'extraire le candidat_id depuis les métadonnées de la room.

    Stratégie (par ordre de priorité) :
    1. ctx.room.metadata (si c'est un dict ou une string JSON)
    2. Variable d'environnement CANDIDAT_ID (pour tests/dev)
    3. None → fallback sur le mode générique

    Retourne le candidat_id ou None.
    """
    # 1) Room metadata
    room_metadata = getattr(ctx.room, "metadata", None)
    if room_metadata:
        # Si c'est déjà un dict
        if isinstance(room_metadata, dict):
            candidat_id = room_metadata.get(CANDIDAT_ID_METADATA_KEY)
            if candidat_id:
                logger.info("candidat_id extrait depuis room.metadata (dict): %s", candidat_id)
                return str(candidat_id)

        # Si c'est une string (JSON)
        if isinstance(room_metadata, str):
            try:
                parsed = json.loads(room_metadata)
                if isinstance(parsed, dict):
                    candidat_id = parsed.get(CANDIDAT_ID_METADATA_KEY)
                    if candidat_id:
                        logger.info("candidat_id extrait depuis room.metadata (JSON): %s", candidat_id)
                        return str(candidat_id)
            except (json.JSONDecodeError, TypeError):
                # Peut-être une string simple = candidat_id direct
                if room_metadata.strip():
                    logger.info("candidat_id interprété depuis room.metadata (string): %s", room_metadata)
                    return room_metadata.strip()

    # 2) Variable d'environnement (fallback dev/test)
    env_candidat_id = os.getenv("CANDIDAT_ID")
    if env_candidat_id:
        logger.info("candidat_id extrait depuis env CANDIDAT_ID: %s", env_candidat_id)
        return env_candidat_id

    return None


def _extract_candidat_id_from_participant(participant) -> Optional[str]:
    """
    Tente d'extraire le candidat_id depuis les attributs du participant.

    LiveKit expose :
    - participant.identity (souvent un nom/ID)
    - participant.attributes (dict de métadonnées custom)
    - participant.metadata (string)

    On vérifie chaque source.
    """
    # 1) participant.attributes (dict custom)
    attrs = getattr(participant, "attributes", None)
    if isinstance(attrs, dict):
        candidat_id = attrs.get(CANDIDAT_ID_METADATA_KEY)
        if candidat_id:
            logger.info("candidat_id extrait depuis participant.attributes: %s", candidat_id)
            return str(candidat_id)

    # 2) participant.metadata (string ou dict)
    meta = getattr(participant, "metadata", None)
    if meta:
        if isinstance(meta, dict):
            candidat_id = meta.get(CANDIDAT_ID_METADATA_KEY)
            if candidat_id:
                logger.info("candidat_id extrait depuis participant.metadata (dict): %s", candidat_id)
                return str(candidat_id)
        if isinstance(meta, str):
            try:
                parsed = json.loads(meta)
                if isinstance(parsed, dict):
                    candidat_id = parsed.get(CANDIDAT_ID_METADATA_KEY)
                    if candidat_id:
                        logger.info("candidat_id extrait depuis participant.metadata (JSON): %s", candidat_id)
                        return str(candidat_id)
            except (json.JSONDecodeError, TypeError):
                pass

    # 3) participant.identity peut être un email (format standard)
    identity = getattr(participant, "identity", None)
    if identity and "@" in str(identity):
        logger.info("candidat_id inféré depuis participant.identity (email): %s", identity)
        return str(identity)

    return None


# ---------------------------------------------------------------------------
# Helpers : chargement fallback de la fiche de poste
# ---------------------------------------------------------------------------

def _load_job_description_text() -> str:
    """
    Charge la fiche de poste depuis data/job_description.txt.

    Utilisé comme fallback quand on n'a pas de candidat_id
    (mode entretien générique).
    """
    try:
        jd_path = os.path.join(os.getcwd(), DEFAULT_JOB_DESCRIPTION_PATH)
        if os.path.isfile(jd_path):
            with open(jd_path, "r", encoding="utf-8") as f:
                return f.read().strip()
    except Exception as e:
        logger.warning("Impossible de charger la fiche de poste: %s", str(e))
    return ""


# ---------------------------------------------------------------------------
# PREWARM : préchargement des connexions et modèles
# ---------------------------------------------------------------------------

def prewarm(proc) -> None:
    """
    Exécuté au démarrage du worker (avant toute room).

    Objectif : éliminer la latence de première connexion pour :
    - Le modèle sentence-transformers (all-MiniLM-L6-v2)
    - Le client ChromaDB + collection cv_embeddings
    - La connexion MongoDB (Motor)

    Le VAD Silero est également chargé ici (comportement existant).
    """
    logger.info("PREWARM: chargement du VAD Silero...")
    proc.userdata["vad"] = silero.VAD.load()

    logger.info("PREWARM: chargement du modèle sentence-transformers...")
    preload_embeddings_model()

    logger.info("PREWARM: initialisation ChromaDB...")
    preload_chroma()

    logger.info("PREWARM: initialisation MongoDB...")
    preload_mongodb()

    logger.info("PREWARM: terminé — toutes les connexions sont prêtes.")


# ---------------------------------------------------------------------------
# ENTRYPOINT : quand un candidat rejoint une room
# ---------------------------------------------------------------------------

async def entrypoint(ctx: JobContext) -> None:
    """
    Point d'entrée principal pour chaque room LiveKit.

    Flux :
    1. Connexion à la room
    2. Attente du participant
    3. Extraction du candidat_id (room metadata → participant → env)
    4. Fallback si absent : mode générique
    5. Construction du contexte dynamique (MongoDB + ChromaDB)
    6. Restauration mémoire Redis (historique d'entretien)
    7. Pipeline sourcing+matching (optionnel, non bloquant)
    8. Création de l'agent RecruteurAgent avec contexte enrichi
    9. Démarrage de la session + accueil personnalisé
    """
    logger.info("Connexion à la salle : %s", ctx.room.name)
    await ctx.connect()

    # ------------------------------------------------------------------
    # Étape 1 : Attendre le participant
    # ------------------------------------------------------------------
    participant = await ctx.wait_for_participant()
    logger.info(
        "Candidat détecté : identity=%s, name=%s",
        getattr(participant, "identity", "?"),
        getattr(participant, "name", "?"),
    )

    # ------------------------------------------------------------------
    # Étape 2 : Extraire le candidat_id
    # ------------------------------------------------------------------
    candidat_id = _extract_candidat_id_from_room(ctx)
    if candidat_id is None:
        candidat_id = _extract_candidat_id_from_participant(participant)

    # ------------------------------------------------------------------
    # Étape 3 : Charger le RAG statique (CV + JD depuis data/)
    # ------------------------------------------------------------------
    chat_ctx: InterviewContext = load_interview_context(data_dir="data")
    job_description_text = (
        chat_ctx.job_description_text.strip()
        or _load_job_description_text()
    )

    # ------------------------------------------------------------------
    # Étape 4 : Contexte dynamique candidat (MongoDB + ChromaDB)
    # ------------------------------------------------------------------
    candidate_ctx: Optional[CandidateDynamicContext] = None
    nom_candidat: str = "Candidat"

    if candidat_id and job_description_text:
        try:
            logger.info(
                "Construction du contexte dynamique pour candidat_id=%s...",
                candidat_id,
            )
            candidate_ctx = await build_candidate_context(
                candidat_id=candidat_id,
                job_description=job_description_text,
            )
            nom_candidat = candidate_ctx.nom
            logger.info(
                "Contexte dynamique prêt : nom=%s, score=%.3f, compétences=%d",
                nom_candidat,
                candidate_ctx.score_cosinus,
                len(candidate_ctx.competences),
            )
        except Exception as e:
            logger.error(
                "Échec construction contexte dynamique → fallback mode générique. "
                "err=%s",
                str(e),
            )
            candidate_ctx = None
    elif candidat_id:
        logger.warning(
            "candidat_id=%s fourni mais aucune fiche de poste → "
            "contexte dynamique limité (pas de matching ChromaDB).",
            candidat_id,
        )
        # Tente quand même un contexte partiel (juste MongoDB)
        try:
            candidate_ctx = await build_candidate_context(
                candidat_id=candidat_id,
                job_description="",
            )
            nom_candidat = candidate_ctx.nom
        except Exception as e:
            logger.error("Contexte partiel échoué: %s", str(e))
    else:
        logger.info(
            "Aucun candidat_id fourni → mode entretien générique "
            "(basé sur data/cv.pdf)."
        )
        nom_candidat = "Candidat"

    # ------------------------------------------------------------------
    # Étape 5 : Mémoire Redis (historique d'entretien)
    # ------------------------------------------------------------------
    interview_memory: Optional[InterviewMemoryData] = None
    interview_memory_repo: Optional[InterviewMemory] = None

    try:
        redis_client = build_redis_client()
        interview_memory_repo = InterviewMemory(redis_client=redis_client)
        interview_memory = await interview_memory_repo.load(room_name=ctx.room.name)

        # Stocke dans userdata pour la persistance continue
        ctx.proc.userdata["interview_memory_repo"] = interview_memory_repo
        ctx.proc.userdata["interview_memory"] = interview_memory

        logger.info(
            "Mémoire Redis chargée (room=%s): %d messages, question_index=%d",
            ctx.room.name,
            len(interview_memory.messages) if interview_memory.messages else 0,
            interview_memory.current_question_index,
        )
    except Exception as e:
        logger.warning(
            "Redis indisponible → fallback mémoire locale (shim). err=%s",
            str(e),
        )
        # Fallback mémoire locale
        interview_memory = InterviewMemoryData(room_name=ctx.room.name)
        ctx.proc.userdata["interview_memory"] = interview_memory

    # ------------------------------------------------------------------
    # Étape 6 : Pipeline sourcing+matching (optionnel, non bloquant)
    # ------------------------------------------------------------------
    try:
        from app.application.sourcing_matching.pipeline import (
            run_sourcing_and_semantic_matching_pipeline,
        )

        cv_text = chat_ctx.cv_text.strip() if chat_ctx.cv_text else ""
        jd_text = job_description_text

        if cv_text and jd_text:
            await run_sourcing_and_semantic_matching_pipeline(
                cv_text=cv_text,
                jd_text=jd_text,
                candidate_cv_url=None,
                top_k=5,
                room_name=ctx.room.name,
            )
            logger.info(
                "Pipeline sourcing+matching terminé (room=%s).",
                ctx.room.name,
            )
        else:
            logger.warning(
                "Pipeline sourcing+matching non exécuté (cv_text=%s, jd_text=%s).",
                "ok" if cv_text else "vide",
                "ok" if jd_text else "vide",
            )
    except Exception as e:
        logger.error(
            "Pipeline sourcing+matching failed → poursuite sans blocage. err=%s",
            str(e),
        )

    # ------------------------------------------------------------------
    # Étape 7 : Création de la session Agent
    # ------------------------------------------------------------------
    session = AgentSession(
        vad=ctx.proc.userdata.get("vad") or silero.VAD.load(),
        stt=build_stt(),
        llm=build_llm(),
        tts=build_tts(),
        turn_handling=build_turn_handling(),
    )

    # ------------------------------------------------------------------
    # Étape 8 : Persistance continue de la conversation (Redis)
    # ------------------------------------------------------------------
    def on_conversation_item_added(event) -> None:
        asyncio.create_task(_handle_conversation_persistence(event))

    async def _handle_conversation_persistence(event) -> None:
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

        content_str = (str(content) if content is not None else "").strip()
        if not content_str:
            return

        normalized_role = str(role).lower() if role is not None else "interlocuteur"
        if normalized_role in {"user", "interlocuteur", "candidate"}:
            normalized_role = "interlocuteur"
        elif normalized_role in {"assistant", "agent"}:
            normalized_role = "agent"

        if getattr(mem_data, "messages", None) is None:
            mem_data.messages = []

        mem_data.messages.append({
            "role": normalized_role,
            "content": content_str,
        })

        if normalized_role == "agent":
            mem_data.current_question_index = (
                int(getattr(mem_data, "current_question_index", 0)) + 1
            )

        # Sauvegarde Redis si le repo est dispo
        if mem_repo is not None:
            try:
                await mem_repo.save(mem_data)
            except Exception as e:
                logger.error("Redis save failed during conversation. err=%s", str(e))

    session.on("conversation_item_added", on_conversation_item_added)

    # ------------------------------------------------------------------
    # Étape 9 : Démarrage de la session avec l'agent enrichi
    # ------------------------------------------------------------------
    await session.start(
        room=ctx.room,
        agent=RecruteurAgent(
            chat_ctx=chat_ctx,
            interview_memory=ctx.proc.userdata.get("interview_memory"),
            candidate_ctx=candidate_ctx,
        ),
    )

    # ------------------------------------------------------------------
    # Étape 10 : Accueil personnalisé
    # ------------------------------------------------------------------
    # Construit le message de salutation selon le contexte disponible
    if candidate_ctx is not None and candidate_ctx.score_cosinus > 0:
        # Contexte dynamique complet : accueil enrichi
        greeting = (
            f"Bonjour {nom_candidat}, je suis le Professeur Penpen. "
            f"Je suis ravi de vous accueillir pour cet entretien. "
            f"Votre profil a retenu notre attention avec un niveau d'adéquation "
            f"{candidate_ctx.niveau_adéquation.lower()} pour le poste. "
            f"Nous allons échanger sur votre parcours et vos compétences. "
            f"Pour commencer, pouvez-vous vous présenter brièvement ?"
        )
    elif candidate_ctx is not None:
        # Contexte partiel (MongoDB ok, pas de matching)
        greeting = (
            f"Bonjour {nom_candidat}, je suis le Professeur Penpen. "
            f"Merci de participer à cet entretien. "
            f"Pour bien démarrer, pouvez-vous vous présenter et me parler "
            f"de votre parcours professionnel ?"
        )
    else:
        # Mode générique (fallback)
        greeting = (
            "Bonjour, je suis le Professeur Penpen, votre recruteur. "
            "Merci de me rejoindre pour cet entretien. "
            "Pour commencer, pouvez-vous vous présenter et me parler "
            "de votre parcours professionnel ?"
        )

    logger.info("Accueil personnalisé : %s", greeting[:120])
    await session.generate_reply(instructions=greeting)


# ---------------------------------------------------------------------------
# Point d'entrée CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
            prewarm_fnc=prewarm,
            agent_name="smartrecrut-ai-agent",
        )
    )

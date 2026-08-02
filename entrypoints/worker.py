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
import importlib
import json
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from dotenv import load_dotenv

from livekit.agents import AgentSession, JobContext, WorkerOptions, cli
from livekit.plugins import silero

# ── Plugins LiveKit importés SUR LE THREAD PRINCIPAL (obligatoire SDK 1.5.7) ──
# Ne PAS mettre ces imports dans des lazy loaders : ils ne fonctionnent que
# s'ils sont chargés sur le thread principal avant le fork des sous-processus.
from livekit.plugins.deepgram import STT as DeepgramSTT
from livekit.plugins.openai import LLM as OpenAILLM
from livekit.plugins.elevenlabs import TTS as ElevenLabsTTS

from app.infrastructure.providers.turn_handling import build_turn_handling_kwargs

if TYPE_CHECKING:
    from redis.asyncio import Redis as AsyncRedis
    from app.application.agent.memory import InterviewMemory, InterviewMemoryData
    from app.application.agent.recruteur_agent import RecruteurAgent
    from app.config.context import CandidateDynamicContext
    from app.infrastructure.providers.context import InterviewContext

# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------
load_dotenv()
logger = logging.getLogger("SmartRecruitAI")

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------
DEFAULT_JOB_DESCRIPTION_PATH = "data/job_description.txt"
DEFAULT_CV_PATH = "data/cv.pdf"
CANDIDAT_ID_METADATA_KEY = "candidat_id"


# ---------------------------------------------------------------------------
# Lazy loaders
# ---------------------------------------------------------------------------

_LazyModule = Any


def _lazy_import(module_path: str) -> _LazyModule:
    return importlib.import_module(module_path)


def _load_interview_context(data_dir: str) -> Any:
    mod = _lazy_import("app.infrastructure.providers.context")
    return mod.load_interview_context(data_dir=data_dir)


def _build_candidate_context(candidat_id: str, job_description: str) -> Any:
    mod = _lazy_import("app.config.context")
    return mod.build_candidate_context(
        candidat_id=candidat_id,
        job_description=job_description,
    )


def _get_candidate_dynamic_context_type() -> Any:
    mod = _lazy_import("app.config.context")
    return mod.CandidateDynamicContext


def _get_database() -> Any:
    """Retourne la base MongoDB (lazy import pour le worker LiveKit)."""
    mod = _lazy_import("app.config.database")
    return mod.get_database()


def _get_interview_context_type() -> Any:
    mod = _lazy_import("app.infrastructure.providers.context")
    return mod.InterviewContext


def _resolve_candidat_doc(identity: str) -> Any:
    """Délègue à evaluation_agent.resolve_candidat_doc (résolution ObjectId/uuid/email/préfixe)."""
    mod = _lazy_import("app.agents.evaluation_agent")
    return mod.resolve_candidat_doc(identity)


def _build_redis_client() -> "AsyncRedis":
    mod = _lazy_import("app.infrastructure.redis.client")
    return mod.build_redis_client()


def _get_interview_memory_and_data() -> tuple[Any, Any]:
    mod = _lazy_import("app.application.agent.memory")
    return mod.InterviewMemory, mod.InterviewMemoryData


def _build_recruteur_agent(chat_ctx: Any, interview_memory: Any, candidate_ctx: Any) -> Any:
    mod = _lazy_import("app.application.agent.recruteur_agent")
    return mod.RecruteurAgent(
        chat_ctx=chat_ctx,
        interview_memory=interview_memory,
        candidate_ctx=candidate_ctx,
    )


def _build_stt() -> Any:
    return DeepgramSTT(model="nova-3", language="fr")


def _build_llm() -> Any:
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        logger.warning("GROQ_API_KEY non definie - fallback sur OpenAI")
        return OpenAILLM(model="gpt-4o-mini")
    return OpenAILLM(
        model="llama-3.3-70b-versatile",
        base_url="https://api.groq.com/openai/v1",
        api_key=groq_api_key,
    )


def _build_tts() -> Any:
    return ElevenLabsTTS(
        model="eleven_turbo_v2_5",
        voice_id="EXAVITQu4vr4xnSDxMaL",
    )


# ---------------------------------------------------------------------------
# Helpers : extraction du candidat_id
# ---------------------------------------------------------------------------

def _extract_candidat_id_from_room(ctx: JobContext) -> Optional[str]:
    room_metadata = getattr(ctx.room, "metadata", None)
    if room_metadata:
        if isinstance(room_metadata, dict):
            candidat_id = room_metadata.get(CANDIDAT_ID_METADATA_KEY)
            if candidat_id:
                logger.info("candidat_id extrait depuis room.metadata (dict): %s", candidat_id)
                return str(candidat_id)
        if isinstance(room_metadata, str):
            try:
                parsed = json.loads(room_metadata)
                if isinstance(parsed, dict):
                    candidat_id = parsed.get(CANDIDAT_ID_METADATA_KEY)
                    if candidat_id:
                        logger.info("candidat_id extrait depuis room.metadata (JSON): %s", candidat_id)
                        return str(candidat_id)
            except (json.JSONDecodeError, TypeError):
                if room_metadata.strip():
                    logger.info("candidat_id interprete depuis room.metadata (string): %s", room_metadata)
                    return room_metadata.strip()
    env_candidat_id = os.getenv("CANDIDAT_ID")
    if env_candidat_id:
        logger.info("candidat_id extrait depuis env CANDIDAT_ID: %s", env_candidat_id)
        return env_candidat_id
    return None


def _extract_candidat_id_from_participant(participant) -> Optional[str]:
    attrs = getattr(participant, "attributes", None)
    if isinstance(attrs, dict):
        candidat_id = attrs.get(CANDIDAT_ID_METADATA_KEY)
        if candidat_id:
            logger.info("candidat_id extrait depuis participant.attributes: %s", candidat_id)
            return str(candidat_id)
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
    identity = getattr(participant, "identity", None)
    if identity and "@" in str(identity):
        logger.info("candidat_id infere depuis participant.identity (email): %s", identity)
        return str(identity)
    return None


# ---------------------------------------------------------------------------
# Helpers : chargement fallback de la fiche de poste
# ---------------------------------------------------------------------------

def _load_job_description_text() -> str:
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


# ---------------------------------------------------------------------------
# PREWARM
# ---------------------------------------------------------------------------

def prewarm(proc) -> None:
    logger.info("PREWARM: chargement du VAD Silero...")
    proc.userdata["vad"] = silero.VAD.load()
    logger.info("PREWARM: VAD charge. Chargements lourds differes a l'entrypoint.")


# ---------------------------------------------------------------------------
# ENTRYPOINT
# ---------------------------------------------------------------------------

async def entrypoint(ctx: JobContext) -> None:
    logger.info("Connexion a la salle : %s", ctx.room.name)
    await ctx.connect()

    # ── Anti-double-agent : Redis lock (non bloquant) ──────────────
    # Note : si le lock est déjà pris (ex. crash précédent), on continue
    # quand même pour garantir que l'agent vocal fonctionne toujours.
    redis_lock_client = None
    try:
        redis_lock_client = _build_redis_client()
        lock_key = f"agent_lock:{ctx.room.name}"
        lock_acquired = await redis_lock_client.setnx(lock_key, "1")
        if not lock_acquired:
            # Lock existant mais on ne bloque pas — le TTL finira par le libérer
            logger.info("Lock Redis deja present pour %s, poursuite (nettoyage differe)", ctx.room.name)
        else:
            await redis_lock_client.expire(lock_key, 3600)
            ctx.proc.userdata["redis_lock_client"] = redis_lock_client
    except Exception as e:
        logger.warning("Redis lock indisponible, poursuite sans: %s", e)

    participant = await ctx.wait_for_participant()
    logger.info(
        "Candidat detecte : identity=%s, name=%s",
        getattr(participant, "identity", "?"),
        getattr(participant, "name", "?"),
    )

    # ── AgentSession ──────────────────────────────────────────────
    session = AgentSession(
        vad=ctx.proc.userdata.get("vad") or silero.VAD.load(),
        stt=_build_stt(),
        llm=_build_llm(),
        tts=_build_tts(),
        **build_turn_handling_kwargs(),
    )

    # Agent avec prompt minimal (contexte charge en background)
    agent = _build_recruteur_agent(
        chat_ctx=None,
        interview_memory=None,
        candidate_ctx=None,
    )

    logger.info(
        "AgentSession creee (STT=%s, LLM=%s, TTS=%s)",
        type(session.stt).__name__ if getattr(session, "stt", None) else "None",
        type(session.llm).__name__ if getattr(session, "llm", None) else "None",
        type(session.tts).__name__ if getattr(session, "tts", None) else "None",
    )

    logger.info("AVANT session.start")

    try:
        await session.start(
            room=ctx.room,
            agent=agent,
            record=True,
        )
        logger.info(
            "APRES session.start : agent connecte avec succes (room=%s)",
            ctx.room.name,
        )
    except Exception:
        logger.exception("ECHEC session.start")
        raise

    # ── Extraction du candidat_id depuis le room_name ────────────
    # Format du room_name : recrut-{candidat_id_short}-interview
    _extracted_candidat_id: Optional[str] = None
    try:
        room_name = ctx.room.name or ""
        if room_name.startswith("recrut-") and room_name.endswith("-interview"):
            _extracted_candidat_id = room_name[len("recrut-"):-len("-interview")]
            if _extracted_candidat_id:
                ctx.proc.userdata["candidat_id"] = _extracted_candidat_id
                logger.info("Candidat_id extrait du room_name: %s", _extracted_candidat_id)
    except Exception:
        pass

    # ── Initialisation sequentielle : memoire → contexte → accueil ─
    async def _initialize_agent():
        """
        Charge tout le contexte sequentiellement, dans le bon ordre :

        1. Memoire Redis (historique de la conversation)
        2. Contexte RAG (chat_ctx, candidate_ctx)
        3. Injection dans l'agent (un seul refresh_context)
        4. Enregistrement du handler de persistance (AVANT le premier message)
        5. Message d'accueil vocal
        """
        try:
            # ── 1. Memoire Redis ───────────────────────────────────
            InterviewMemory, InterviewMemoryData = _get_interview_memory_and_data()
            redis_client = _build_redis_client()
            interview_memory_repo = InterviewMemory(redis_client=redis_client)
            interview_memory = await interview_memory_repo.load(room_name=ctx.room.name)

            ctx.proc.userdata["interview_memory_repo"] = interview_memory_repo
            ctx.proc.userdata["interview_memory"] = interview_memory
            logger.info(
                "INIT: Memoire Redis chargee (room=%s): %d messages, question_index=%d",
                ctx.room.name,
                len(interview_memory.messages) if interview_memory.messages else 0,
                interview_memory.current_question_index,
            )

            # ── 2. Contexte RAG (candidat + CV + JD) ───────────────
            # Résout le vrai document candidat en MongoDB à partir du préfixe
            # extrait du room_name (ObjectId tronqué), de l'uuid ou de l'email.
            candidat_id = ctx.proc.userdata.get("candidat_id")
            candidat_doc = None
            if candidat_id:
                try:
                    candidat_doc = await _resolve_candidat_doc(candidat_id)
                except Exception as e:
                    logger.warning("INIT: Échec résolution candidat %s: %s", candidat_id, str(e))

            chat_ctx = None
            candidate_ctx = None
            candidat_nom = "Candidat"

            if candidat_doc is not None:
                # ID MongoDB complet pour le contexte dynamique (ChromaDB lookup)
                full_candidat_id = str(candidat_doc.get("_id", candidat_id))
                ctx.proc.userdata["candidat_id"] = full_candidat_id
                candidat_nom = candidat_doc.get("nom") or "Candidat"
                ctx.proc.userdata["candidat_nom"] = candidat_nom

                # 2a. Fiche de poste depuis MongoDB (la plus récente) sinon fallback TXT
                job_description = ""
                try:
                    db = _get_database()
                    jd_doc = await db.job_descriptions.find_one(
                        {}, sort=[("created_at", -1)]
                    )
                    if jd_doc and jd_doc.get("texte"):
                        job_description = jd_doc["texte"]
                except Exception as e:
                    logger.warning("INIT: JD MongoDB indisponible: %s", str(e))
                if not job_description:
                    job_description = _load_job_description_text()

                # 2b. Texte CV du candidat stocké en base (si présent)
                cv_text = candidat_doc.get("cv_text") or ""

                # 2c. Contexte dynamique candidat (MongoDB + ChromaDB → score, compétences)
                try:
                    candidate_ctx = await _build_candidate_context(
                        candidat_id=full_candidat_id,
                        job_description=job_description or "",
                    )
                except Exception as e:
                    logger.warning("INIT: build_candidate_context échoué: %s", str(e))
                    candidate_ctx = None

                # 2d. Contexte RAG statique (CV brut + JD) — priorité au CV
                #     stocké en base, sinon fallback sur le premier CV de data/cvs/
                try:
                    if not cv_text:
                        interview_context_data = _load_interview_context(data_dir="data")
                        cv_text = interview_context_data.cv_text
                except Exception as e:
                    logger.warning("INIT: chargement CV fallback échoué: %s", str(e))

                InterviewContextType = _get_interview_context_type()
                chat_ctx = InterviewContextType(
                    cv_text=cv_text,
                    job_description_text=job_description,
                )
                logger.info(
                    "INIT: Candidat résolu %s (%s) — JD=%d car., CV=%d car., candidate_ctx=%s",
                    candidat_nom,
                    full_candidat_id,
                    len(job_description),
                    len(cv_text),
                    "OK" if candidate_ctx else "None",
                )
            else:
                # Fallback : aucun candidat résolu → entretien général basé sur data/
                try:
                    interview_context_data = _load_interview_context(data_dir="data")
                    InterviewContextType = _get_interview_context_type()
                    chat_ctx = InterviewContextType(
                        cv_text=interview_context_data.cv_text,
                        job_description_text=interview_context_data.job_description_text,
                    )
                except Exception as e:
                    logger.warning("INIT: contexte fallback échoué: %s", str(e))

            ctx.proc.userdata["chat_ctx"] = chat_ctx
            ctx.proc.userdata["candidate_ctx"] = candidate_ctx

            # ── 3. Injection unique dans l'agent ───────────────────
            # Utilise update_instructions() (async) pour propager réellement
            # le prompt au LLM — sans cela le modèle continue avec l'ancien
            # prompt minimal et peut s'inventer une autre identité.
            await agent.refresh_context(
                chat_ctx=chat_ctx,
                interview_memory=interview_memory,
                candidate_ctx=candidate_ctx,
            )
            logger.info(
                "INIT: Contexte injecte (chat_ctx=%s, mem=%s, candidate_ctx=%s)",
                "OK" if chat_ctx else "None",
                "OK" if interview_memory else "None",
                "OK" if candidate_ctx else "None",
            )

            # ── 4. Handler de persistance (AVANT le premier message) ─
            def on_conversation_item_added(event) -> None:
                asyncio.create_task(_persist_conversation_item(event, ctx))

            async def _persist_conversation_item(event, ctx_) -> None:
                mem_data = ctx_.proc.userdata.get("interview_memory")
                mem_repo = ctx_.proc.userdata.get("interview_memory_repo")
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
                mem_data.messages.append({"role": normalized_role, "content": content_str})
                if normalized_role == "agent":
                    idx = int(getattr(mem_data, "current_question_index", 0))
                    mem_data.current_question_index = idx + 1
                if mem_repo is not None:
                    try:
                        await mem_repo.save(mem_data)
                    except Exception as e:
                        logger.error("Redis save failed key=%s err=%s",
                                     f"interview_memory:v1:{ctx_.room.name}", str(e))

            session.on("conversation_item_added", on_conversation_item_added)
            logger.info("INIT: Handler de persistance enregistre (conversation_item_added)")

            # ── 5. Message d'accueil vocal ─────────────────────────
            # Professeur Penpen est LE recruteur : c'est lui qui ouvre la
            # conversation en saluant d'abord le candidat (formule de
            # politesse personnalisée avec son nom) avant de passer aux
            # questions. Le persona et le déroulement de l'entretien sont
            # portés par le system prompt injecté plus haut.
            #
            # Utilise session.say() (et non generate_reply) : le texte est
            # synthétisé DIRECTEMENT par le TTS, sans passer par le LLM.
            # generate_reply(instructions=greeting) laisse le LLM reformuler
            # librement l'accueil — c'est ce qui permettait à l'agent de
            # s'inventer une autre identité au premier message malgré le
            # system prompt.
            greeting_nom = ctx.proc.userdata.get("candidat_nom") or "Candidat"
            greeting = (
                f"Bonjour {greeting_nom}, je suis le Professeur Penpen, votre recruteur. "
                "Je vous remercie d'avoir accepté de participer à cet entretien. "
                "Bien vouloir vous présenter en quelques mots et me parler "
                "de votre parcours professionnel, je vous en prie."
            )
            logger.info("INIT: Envoi de l'accueil vocal pour %s...", greeting_nom)
            session.say(greeting)
            logger.info("INIT: Accueil vocal envoye avec succes")

        except Exception:
            logger.exception("INIT: Echec de l'initialisation agent")

    asyncio.create_task(_initialize_agent())

    # ── Handler de fin de session (sauvegarde finale + évaluation + nettoyage) ──
    async def _shutdown_agent():
        """
        Sauvegarde finale de la memoire Redis, déclenche l'évaluation NLP/ML
        sur la transcription complète, puis nettoie le lock.
        """
        try:
            candidat_id = ctx.proc.userdata.get("candidat_id")
            mem_data = ctx.proc.userdata.get("interview_memory")
            mem_repo = ctx.proc.userdata.get("interview_memory_repo")

            if mem_data is not None and mem_repo is not None:
                try:
                    await mem_repo.save(mem_data)
                    logger.info(
                        "SHUTDOWN: Memoire sauvegardee (room=%s, %d messages)",
                        ctx.room.name,
                        len(mem_data.messages) if mem_data.messages else 0,
                    )

                    # ── Déclenchement de l'évaluation NLP/ML ────────────
                    # Garde anti-double : si /interview/end a déjà déclenché
                    # l'évaluation (evaluation_status="in_progress") ou si le
                    # rapport existe déjà (EVALUATED/"done"), on ne relance pas.
                    evaluation_already_handled = False
                    if candidat_id:
                        try:
                            candidat_doc = await _resolve_candidat_doc(candidat_id)
                            if candidat_doc is not None:
                                evaluation_already_handled = (
                                    candidat_doc.get("decision_status") == "EVALUATED"
                                    or candidat_doc.get("evaluation_status") in ("in_progress", "done")
                                )
                        except Exception as resolve_err:
                            logger.warning(
                                "SHUTDOWN: Résolution candidat %s échouée: %s",
                                candidat_id, str(resolve_err),
                            )

                    if evaluation_already_handled:
                        logger.info(
                            "SHUTDOWN: Évaluation déjà déclenchée pour %s — skip",
                            candidat_id,
                        )
                    elif candidat_id and getattr(mem_data, "messages", None):
                        messages = mem_data.messages
                        transcription_text = "\n".join(
                            f"{m.get('role', '?').upper()}: {m.get('content', '')}"
                            for m in messages
                            if m.get("content")
                        )
                        if transcription_text.strip():
                            try:
                                logger.info(
                                    "SHUTDOWN: Déclenchement évaluation pour %s (%d car.)",
                                    candidat_id,
                                    len(transcription_text),
                                )
                                from app.application.evaluation.runner import evaluate_interaction_async
                                asyncio.create_task(
                                    evaluate_interaction_async(
                                        participant_identity=candidat_id,
                                        transcript=transcription_text,
                                    )
                                )
                                logger.info(
                                    "SHUTDOWN: Évaluation lancée pour %s",
                                    candidat_id,
                                )
                            except Exception as eval_err:
                                logger.error(
                                    "SHUTDOWN: Echec déclenchement évaluation: %s",
                                    eval_err,
                                )

                    # Fermeture propre du client memoire
                    if hasattr(mem_repo, '_redis') and mem_repo._redis is not None:
                        await mem_repo._redis.aclose()
                except Exception as e:
                    logger.error("SHUTDOWN: Echec sauvegarde memoire: %s", e)

            # Nettoyage du lock Redis (réutilise la connexion existante)
            lock_client = ctx.proc.userdata.get("redis_lock_client")
            if lock_client is not None:
                try:
                    lock_key = f"agent_lock:{ctx.room.name}"
                    await lock_client.delete(lock_key)
                    logger.info("SHUTDOWN: Lock Redis supprime (%s)", lock_key)
                    await lock_client.aclose()
                except Exception as e:
                    logger.warning("SHUTDOWN: Echec nettoyage lock: %s", e)

        except Exception:
            logger.exception("SHUTDOWN: Erreur lors du shutdown")

    ctx.room.on("disconnected", lambda room: asyncio.create_task(_shutdown_agent()))
    logger.info("Handler de fin de session enregistre (room.disconnected)")


# ---------------------------------------------------------------------------
# Point d'entree CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
            prewarm_fnc=prewarm,
            agent_name="SmartRecruitAI",
        )
    )

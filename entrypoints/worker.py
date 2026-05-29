"""
Point d'entrée du worker LiveKit Agent (Vocal).
"""

import logging
import asyncio
from dotenv import load_dotenv

from livekit.agents import (
    AgentSession,
    JobContext,
    WorkerOptions,
    cli,
)
from livekit.plugins import silero

from app.application.agent.memory import InterviewMemory
from app.application.agent.recruteur_agent import RecruteurAgent
from app.infrastructure.providers.context import load_interview_context
from app.infrastructure.providers.llm import build_llm
from app.infrastructure.redis.client import build_redis_client
from app.infrastructure.providers.stt import build_stt
from app.infrastructure.providers.tts import build_tts
from app.infrastructure.providers.turn_handling import build_turn_handling

# ---------------- BOOTSTRAP / CONFIG ----------------
load_dotenv()
logger = logging.getLogger("recruteur-agent")

# ---------------- PREWARM ----------------
def prewarm(proc):
    proc.userdata["vad"] = silero.VAD.load()

# ---------------- ENTRYPOINT (WORKER) ----------------
async def entrypoint(ctx: JobContext):
    logger.info(f"Connexion à la salle : {ctx.room.name}")
    await ctx.connect()

    # ✅ IMPORTANT : attendre le participant AVANT session.start()
    participant = await ctx.wait_for_participant()
    logger.info(f"Candidat détecté : {participant.identity}")

    chat_ctx = load_interview_context(data_dir="data")

    # ---------------- MEMOIRE (REDIS) ----------------
    try:
        redis_client = build_redis_client()
        interview_memory = InterviewMemory(redis_client=redis_client)
        loaded = await interview_memory.load(room_name=ctx.room.name)

        ctx.proc.userdata["interview_memory_repo"] = interview_memory
        ctx.proc.userdata["interview_memory"] = loaded

        logger.info("Mémoire chargée depuis Redis (room=%s)", ctx.room.name)
    except Exception as e:
        logger.error("Redis indisponible => fallback mémoire locale. err=%s", str(e))
        ctx.proc.userdata["interview_memory"] = InterviewMemoryDataShim(
            room_name=ctx.room.name
        )

    # ---------------- PIPELINE SOURCING + MATCHING (AUTONOME) ----------------
    # Contrainte : prépare les données (ChromaDB + PostgreSQL shortlists/candidats)
    # avant de démarrer l’agent LiveKit.
    try:
        from app.application.sourcing_matching.pipeline import run_sourcing_and_semantic_matching_pipeline

        if chat_ctx.cv_text.strip() and chat_ctx.job_description_text.strip():
            await run_sourcing_and_semantic_matching_pipeline(
                cv_text=chat_ctx.cv_text,
                jd_text=chat_ctx.job_description_text,
                candidate_cv_url=None,
                top_k=5,
                room_name=ctx.room.name,
            )
            logger.info("Sourcing+Matching pipeline terminée (room=%s).", ctx.room.name)
        else:
            logger.warning(
                "Sourcing+Matching non exécuté car cv_text/jd_text vides (room=%s).",
                ctx.room.name,
            )
    except Exception as e:
        # On ne doit jamais casser le worker LiveKit si le pipeline échoue
        logger.error("Pipeline sourcing+matching failed => fallback sans blocage. err=%s", str(e))

    session = AgentSession(
        vad=ctx.proc.userdata.get("vad") or silero.VAD.load(),
        stt=build_stt(),
        llm=build_llm(),
        tts=build_tts(),
        turn_handling=build_turn_handling(),
    )

    # ---------------- PERSISTANCE ----------------
    def on_conversation_item_added(event) -> None:
        asyncio.create_task(_handle_conversation_persistence(event))

    async def _handle_conversation_persistence(event) -> None:
        interview_memory_data = ctx.proc.userdata.get("interview_memory")
        interview_memory_repo = ctx.proc.userdata.get("interview_memory_repo")

        if interview_memory_data is None or interview_memory_repo is None:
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

        if getattr(interview_memory_data, "messages", None) is None:
            interview_memory_data.messages = []

        interview_memory_data.messages.append(
            {
                "role": normalized_role,
                "content": content_str,
            }
        )

        if normalized_role == "agent":
            interview_memory_data.current_question_index = int(
                getattr(interview_memory_data, "current_question_index", 0)
            ) + 1

        try:
            await interview_memory_repo.save(interview_memory_data)
        except Exception as e:
            logger.error("Redis save failed during conversation. err=%s", str(e))

    session.on("conversation_item_added", on_conversation_item_added)

    # ✅ Maintenant on démarre la session
    await session.start(
        room=ctx.room,
        agent=RecruteurAgent(
            chat_ctx=chat_ctx,
            interview_memory=ctx.proc.userdata.get("interview_memory"),
        ),
    )

    # ✅ Puis on fait parler l’agent
    await session.generate_reply(
        instructions="Salue le candidat, présente-toi comme Professeur Penpen, puis demande-lui de se présenter."
    )

if __name__ == "__main__":
    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
            prewarm_fnc=prewarm,
            agent_name="ai-recruiter-agent",
        )
    )

class InterviewMemoryDataShim:
    def __init__(self, room_name: str):
        self.room_name = room_name
        self.current_question_index = 0
        self.messages = []

"""Agent vocal SmartRecruitAI (fonctions LiveKit importables).

Les fonctions ``entrypoint`` et ``prewarm`` doivent vivre dans un module
importable (et non dans ``__main__.py``) : LiveKit Agents les sérialise
(pickle) pour les sous-processus ``multiprocessing`` lancés via
forkserver/spawn. Référencées sous ``__main__.prewarm``, les sous-processus
ne peuvent pas les résoudre (``__main__`` y est le module built-in) et
échouent avec ``Can't get attribute 'prewarm'``.
"""

from __future__ import annotations

import logging
import threading
from typing import Optional

from livekit.agents import AgentSession, JobContext
from livekit.plugins import silero

from entrypoints.worker.config import (
    build_llm,
    build_recruteur_agent,
    build_redis_client,
    build_stt,
    build_tts,
    build_turn_handling_kwargs,
)
from entrypoints.worker.context import initialize_agent
from entrypoints.worker.shutdown import shutdown_agent

logger = logging.getLogger("SmartRecruitAI")


# ---------------------------------------------------------------------------
# PREWARM
# ---------------------------------------------------------------------------

def prewarm(proc) -> None:
    logger.info("PREWARM: chargement du VAD Silero...")
    # Seuil d'activation releve pour ignorer les artefacts audio courts
    # causes par une connexion instable (paquets perdus, gigue) sans
    # toucher au delai de fin de parole (min_silence_duration reste au
    # defaut) afin de ne pas changer le temps de reaction de l'agent.
    proc.userdata["vad"] = silero.VAD.load(activation_threshold=0.6)
    logger.info("PREWARM: VAD charge. Chargements lourds differes a l'entrypoint.")

    # Indexation de la base de connaissances RAG (CORRECTIF AUDIT) :
    # lancee dans un thread daemon pour ne pas bloquer la voix du worker.
    try:
        def _index_benchmarks_background() -> None:
            try:
                from app.config.context import preload_embeddings_model
                preload_embeddings_model()
                logger.info("PREWARM: modèle sentence-transformers préchargé.")

                from app.services.eval_rag_service import ensure_benchmarks_indexed
                indexed = ensure_benchmarks_indexed()
                if indexed:
                    logger.info("PREWARM: base de connaissances RAG indexee (eval_benchmarks).")
                else:
                    logger.error(
                        "PREWARM: impossible d'indexer les benchmarks RAG. "
                        "Le Few-Shot sera indisponible jusqu'a reussite."
                    )
            except Exception as e:
                logger.error("PREWARM: erreur indexation benchmarks: %s", str(e)[:200])

        threading.Thread(
            target=_index_benchmarks_background,
            name="prewarm-rag-indexing",
            daemon=True,
        ).start()
        logger.info("PREWARM: indexation RAG lancée en arrière-plan (non bloquante)")
    except Exception as e:
        logger.error("PREWARM: erreur lancement indexation benchmarks: %s", str(e)[:200])


# ---------------------------------------------------------------------------
# ENTRYPOINT
# ---------------------------------------------------------------------------

async def entrypoint(ctx: JobContext) -> None:
    logger.info("Connexion a la salle : %s", ctx.room.name)
    await ctx.connect()

    # ctx.proc.userdata est scope au PROCESS worker (reutilise entre
    # plusieurs entretiens successifs), pas au job/room courant. On purge
    # ici les cles propres a une session pour eviter qu'un candidat_id,
    # un lock Redis ferme ou un contexte d'entretien precedent ne fuite
    # vers le nouvel entretien (cause d'un agent muet + evaluation non
    # declenchee au 2e entretien). On conserve "vad" (charge en prewarm).
    for _stale_key in (
        "redis_lock_client",
        "candidat_id",
        "candidat_nom",
        "chat_ctx",
        "candidate_ctx",
        "interview_memory",
        "interview_memory_repo",
    ):
        ctx.proc.userdata.pop(_stale_key, None)

    # Anti-double-agent : Redis lock (non bloquant).
    redis_lock_client = None
    try:
        redis_lock_client = build_redis_client()
        lock_key = f"agent_lock:{ctx.room.name}"
        lock_acquired = await redis_lock_client.setnx(lock_key, "1")
        if not lock_acquired:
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

    # AgentSession.
    llm_instance = build_llm()
    logger.info("LLM instance: %s", type(llm_instance).__name__)

    session = AgentSession(
        vad=ctx.proc.userdata.get("vad") or silero.VAD.load(activation_threshold=0.6),
        stt=build_stt(),
        llm=llm_instance,
        tts=build_tts(),
        **build_turn_handling_kwargs(),
    )

    agent = build_recruteur_agent(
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

    # Extraction du candidat_id depuis le room_name
    # (format : recrut-{candidat_id_short}-interview).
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

    await session.start(room=ctx.room, agent=agent, record=True)
    logger.info("session.start OK (room=%s)", ctx.room.name)

    # Initialisation sequentielle : memoire → contexte → persistance.
    await initialize_agent(ctx, session, agent)

    # Handler de fin de session via le mecanisme officiel LiveKit.
    async def _on_shutdown() -> None:
        await shutdown_agent(ctx)

    ctx.add_shutdown_callback(_on_shutdown)
    logger.info("Handler de shutdown enregistre")

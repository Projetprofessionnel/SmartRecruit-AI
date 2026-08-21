"""
Initialisation du contexte de l'agent recruteur dans une room.

Extrait de l'ancien ``entrypoints/worker.py`` : la séquence d'initialisation
(mémoire Redis, résolution candidat, contexte RAG, injection dans l'agent,
enregistrement de la persistance et accueil vocal) est isolée ici pour
alléger le point d'entrée.
"""

from __future__ import annotations

import logging
from typing import Any

from entrypoints.worker.config import (
    build_candidate_context,
    build_recruteur_agent,
    build_redis_client,
    get_database,
    get_interview_context_type,
    get_interview_memory_and_data,
    load_interview_context,
    load_job_description_text,
    resolve_candidat_doc,
)
from entrypoints.worker.persistence import on_conversation_item_added_factory

logger = logging.getLogger("SmartRecruitAI")


async def initialize_agent(ctx: Any, session: Any, agent: Any) -> None:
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
        InterviewMemory, InterviewMemoryData = get_interview_memory_and_data()
        redis_client = build_redis_client()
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
                candidat_doc = await resolve_candidat_doc(candidat_id)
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
                db = get_database()
                jd_doc = await db.job_descriptions.find_one(
                    {}, sort=[("created_at", -1)]
                )
                if jd_doc and jd_doc.get("texte"):
                    job_description = jd_doc["texte"]
            except Exception as e:
                logger.warning("INIT: JD MongoDB indisponible: %s", str(e))
            if not job_description:
                job_description = load_job_description_text()

            # 2b. Texte CV du candidat stocké en base (si présent)
            cv_text = candidat_doc.get("cv_text") or ""

            # 2c. Contexte dynamique candidat (MongoDB + ChromaDB → score, compétences)
            try:
                candidate_ctx = await build_candidate_context(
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
                    interview_context_data = load_interview_context(data_dir="data")
                    cv_text = interview_context_data.cv_text
            except Exception as e:
                logger.warning("INIT: chargement CV fallback échoué: %s", str(e))

            InterviewContextType = get_interview_context_type()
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
                interview_context_data = load_interview_context(data_dir="data")
                InterviewContextType = get_interview_context_type()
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
        session.on("conversation_item_added", on_conversation_item_added_factory(ctx))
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
        greeting_nom = ctx.proc.userdata.get("candidat_nom") or "Candidat"
        greeting = (
            f"Bonjour {greeting_nom}, je suis le Professeur Penpen, votre recruteur. "
            "Je vous remercie d'avoir accepté de participer à cet entretien. "
            "Bien vouloir vous présenter en quelques mots et me parler "
            "de votre parcours professionnel, je vous en prie."
        )
        logger.info("INIT: Envoi de l'accueil vocal pour %s...", greeting_nom)
        await session.say(greeting)
        logger.info("INIT: Accueil vocal envoye avec succes")

    except Exception:
        logger.exception("INIT: Echec de l'initialisation agent")

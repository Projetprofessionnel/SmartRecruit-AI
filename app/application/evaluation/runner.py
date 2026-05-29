import asyncio
import json
from datetime import datetime, timezone
from typing import Any

from livekit.agents.llm.chat_context import ChatContext

from app.infrastructure.providers.llm import build_llm
from app.infrastructure.database.session import get_session
from app.infrastructure.database.models.candidat import Candidat
from app.infrastructure.database.models.evaluation import Evaluation


def _extract_json_object(text: str) -> str:
    """
    Extrait la première "grosse" portion JSON d'une chaîne.

    Le LLM peut parfois renvoyer du texte autour du JSON.
    Ici on sécurise le parse en prenant le contenu entre la première '{'
    et la dernière '}'.
    """
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("JSON non trouvé dans la réponse LLM.")
    return text[start : end + 1]


async def evaluate_interaction_async(*, participant_identity: str, transcript: str) -> None:
    """
    Fonction d'évaluation "slow path" (asynchrone).

    But :
    - Évaluer la pertinence / clarté / cohérence d'une interaction à partir de la transcription
      (et uniquement texte), sans bloquer le flux vocal principal.
    - Puis persister le résultat dans PostgreSQL.

    Paramètres :
    - participant_identity : identifiant du candidat (ici interprété comme email)
    - transcript : transcription textuelle à analyser
    """
    # Yield non-bloquant : rend la main immédiatement à la boucle d'event loop.
    await asyncio.sleep(0)

    # ---------------- 1) Préparer le LLM ----------------
    llm = build_llm()

    # Pour ne pas dépendre d'un historique complexe, on construit un ChatContext
    # minimal : une instruction system + un message user avec transcript.
    #
    # On demande explicitement un JSON avec les clés attendues.
    chat_ctx = ChatContext.empty()
    chat_ctx.add_message(
        role="system",
        content=(
            "Tu es un évaluateur strict et bienveillant.\n"
            "Tu dois noter une conversation d'entretien à partir d'une transcription.\n\n"
            "Tu DOIS retourner UNIQUEMENT un objet JSON avec cette structure exacte :\n"
            "{\n"
            '  "score_pertinence": float,\n'
            '  "score_clarte": float,\n'
            '  "score_coherence": float,\n'
            '  "commentaires_ia": "string (résumé des points clés et recommandation)"\n'
            "}\n\n"
            "Chaque score doit être compris entre 0.0 et 10.0.\n"
            "- score_pertinence: Le candidat a-t-il répondu précisément aux questions posées ?\n"
            "- score_clarte: Le discours était-il structuré et compréhensible ?\n"
            "- score_coherence: Les réponses sont-elles logiques par rapport au CV et au poste ?\n\n"
            "commentaires_ia doit contenir :\n"
            "- un court résumé des points clés\n"
            "- une recommandation au format : Decision: A recruter / Revoir / Rejeter\n\n"
            "Règles :\n"
            "- Renvoie des nombres (pas des strings) pour les scores.\n"
            "- commentaires_ia doit rester concis.\n"
        ),
    )
    chat_ctx.add_message(
        role="user",
        content=(
            "Transcription de l'entretien :\n"
            f"{transcript}\n\n"
            "Évalue maintenant et renvoie le JSON demandé."
        ),
    )

    # ---------------- 2) Appeler le LLM ----------------
    # LiveKit LLM.chat renvoie un LLMStream async.
    # On collecte les chunks de texte pour reconstituer la réponse.
    async with llm.chat(chat_ctx=chat_ctx) as stream:
        chunks: list[str] = []
        async for chunk in stream:
            # chunk.delta.content devrait contenir la partie texte incrémentale
            # (selon le modèle et provider).
            if getattr(chunk.delta, "content", None):
                chunks.append(chunk.delta.content)

    llm_raw_text = "".join(chunks).strip()

    try:
        parsed_json = json.loads(_extract_json_object(llm_raw_text))

        # Validation minimale du format.
        required_fields = ["score_pertinence", "score_clarte", "score_coherence", "commentaires_ia"]
        missing = [f for f in required_fields if f not in parsed_json]
        if missing:
            raise ValueError(f"JSON LLM incomplet, champs manquants={missing}")

        # Récupère et convertit les scores.
        score_pertinence = float(parsed_json["score_pertinence"])
        score_clarte = float(parsed_json["score_clarte"])
        score_coherence = float(parsed_json["score_coherence"])
        commentaires_ia = str(parsed_json.get("commentaires_ia", ""))

    except Exception:
        # On ne doit jamais casser la logique principale à cause de l'évaluation.
        # (transcription ok, mais JSON ou conversion en scores a échoué)
        return

    # ---------------- 3) Persister en DB ----------------
    # NB : le schéma init.sql impose champs NOT NULL et UUID.
    # participant_identity est utilisé comme email (donc candidat unique par email).
    async with get_session() as session:
        candidat_email = participant_identity.strip()
        candidat_nom = participant_identity.strip()

        # Récupère le candidat existant par email.
        # (table init.sql : email NOT NULL, mais aucune contrainte UNIQUE n'est définie.)
        # On applique donc une logique "first found" si plusieurs existent.
        from sqlalchemy import select

        result = await session.execute(
            select(Candidat).where(Candidat.email == candidat_email).limit(1)
        )
        candidat = result.scalar_one_or_none()

        if candidat is None:
            # Génération UUID : gérée par la DB via DEFAULT gen_random_uuid()
            candidat = Candidat(
                nom=candidat_nom,
                email=candidat_email,
                telephone=None,
                cv_url=None,
                created_at=datetime.now(timezone.utc),
            )
            session.add(candidat)
            await session.flush()  # récupère candidat.id

        evaluation = Evaluation(
            candidat_id=candidat.id,
            date_entretien=datetime.now(timezone.utc),
            score_pertinence=score_pertinence,
            score_clarte=score_clarte,
            score_coherence=score_coherence,
            transcription_complete=transcript,
            commentaires_ia=commentaires_ia,
        )
        session.add(evaluation)
        await session.commit()

    # Important : ne pas remonter d'exception (sinon évaluation pourrait impacter le worker).
    return


def evaluate_interaction_background(
    *,
    participant_identity: str,
    transcript: str,
    background_tasks=None,
) -> None:
    """
    Déclenche l'évaluation en arrière-plan.

    Objectif :
    - Permettre d'ajouter de l'évaluation sans impacter la latence perçue
      par l'utilisateur (STT/LLM/TTS restent le fast path).
    """
    if background_tasks is not None:
        background_tasks.add_task(
            evaluate_interaction_async,
            participant_identity=participant_identity,
            transcript=transcript,
        )
        return

    asyncio.create_task(
        evaluate_interaction_async(
            participant_identity=participant_identity,
            transcript=transcript,
        )
    )

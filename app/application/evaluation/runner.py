"""
Module d'évaluation hybride (LLM Groq + NLP/ML) des entretiens.

Flux :
1. Le LLM (Groq/Llama-3) produit une évaluation qualitative (commentaires_ia,
   scores pertinence/clarté/cohérence, recommandation).
2. Le NLP/ML evaluator (CustomMLEvaluator) calcule 6 scores (pertinence,
   clarté, cohérence, maîtrise technique, soft skills, argumentation) +
   forces/faiblesses/synthèse.
3. Les deux sont fusionnés et persistés dans MongoDB.candidats.evaluations.

Contrat : 100% asynchrone, les erreurs NLP/ML ne cassent pas le flux LLM,
          tolérance à l'absence du modèle .pkl.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from typing import Any, Optional

from livekit.agents.llm.chat_context import ChatContext

from app.infrastructure.providers.llm import build_llm
from app.config.database import get_database
from app.models.schemas import EvaluationSchema

logger = logging.getLogger("smartrecrut-ai-agent")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_json_object(text: str) -> str:
    """
    Extrait la première portion JSON d'une chaîne.

    Le LLM peut parfois renvoyer du texte autour du JSON.
    On sécurise en prenant le contenu entre la première '{' et la dernière '}'.
    """
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("JSON non trouvé dans la réponse LLM.")
    return text[start : end + 1]


# ---------------------------------------------------------------------------
# Évaluation hybride (LLM + NLP/ML)
# ---------------------------------------------------------------------------

async def evaluate_interaction_async(
    *,
    participant_identity: str,
    transcript: str,
) -> Optional[str]:
    """
    Fonction d'évaluation hybride "slow path" (asynchrone).

    Étapes :
    1. Évaluation LLM (Groq) → scores pertinence/clarté/cohérence + commentaires_ia
    2. Évaluation NLP/ML (CustomMLEvaluator) → 6 scores + forces/faiblesses/synthèse
    3. Fusion des deux évaluations
    4. Persistance dans MongoDB.candidats.evaluations ($push)

    Args:
        participant_identity: identifiant du candidat (email ou nom)
        transcript: transcription textuelle complète de l'entretien

    Returns:
        L'ID de l'évaluation créée, ou None si l'évaluation a échoué.
    """
    await asyncio.sleep(0)

    # ------------------------------------------------------------------
    # 1) Évaluation LLM (Groq)
    # ------------------------------------------------------------------
    llm_scores: dict[str, Any] = {}
    try:
        llm_scores = await _llm_evaluate(transcript)
    except Exception as e:
        logger.error("Évaluation LLM échouée : %s. Poursuite avec les scores NLP/ML seuls.", str(e))
        # On continue avec les scores NLP/ML seulement

    # ------------------------------------------------------------------
    # 2) Évaluation NLP/ML
    # ------------------------------------------------------------------
    nlp_scores: dict[str, Any] = {}
    try:
        from app.evaluation.nlp_evaluator import get_evaluator

        evaluator = get_evaluator()
        nlp_scores = await evaluator.evaluate_transcript(transcript)
        logger.info(
            "Évaluation NLP/ML terminée (modèle chargé=%s). Scores moyens=%.1f",
            evaluator.is_model_loaded,
            sum(nlp_scores.get(k, 5.0) for k in [
                "score_pertinence", "score_clarte", "score_coherence",
                "score_maitrise_technique", "score_soft_skills", "score_argumentation",
            ]) / 6,
        )
    except Exception as e:
        logger.error("Évaluation NLP/ML échouée : %s. Utilisation des scores LLM seuls.", str(e))
        # Continue avec les scores LLM seulement

    # ------------------------------------------------------------------
    # 3) Fusion des scores
    # ------------------------------------------------------------------
    # Priorité : NLP/ML pour les 3 scores de base si disponible, sinon LLM
    score_pertinence = float(
        nlp_scores.get("score_pertinence")
        or llm_scores.get("score_pertinence", 5.0)
    )
    score_clarte = float(
        nlp_scores.get("score_clarte")
        or llm_scores.get("score_clarte", 5.0)
    )
    score_coherence = float(
        nlp_scores.get("score_coherence")
        or llm_scores.get("score_coherence", 5.0)
    )

    # Scores NLP/ML uniquement (le LLM ne les fournit pas)
    score_maitrise_technique = float(nlp_scores.get("score_maitrise_technique", 5.0))
    score_soft_skills = float(nlp_scores.get("score_soft_skills", 5.0))
    score_argumentation = float(nlp_scores.get("score_argumentation", 5.0))

    # Commentaires IA : priorité au LLM (plus qualitatif), fallback NLP
    commentaires_ia = str(
        llm_scores.get("commentaires_ia")
        or nlp_scores.get("synthese", "")
    )

    # Forces / faiblesses / synthèse : NLP/ML uniquement
    forces = nlp_scores.get("forces") or []
    faiblesses = nlp_scores.get("faiblesses") or []
    synthese = str(nlp_scores.get("synthese") or commentaires_ia)

    # ------------------------------------------------------------------
    # 4) Persistance dans MongoDB
    # ------------------------------------------------------------------
    db = get_database()
    candidat_email = participant_identity.strip()
    candidat_nom = participant_identity.strip()

    evaluation = EvaluationSchema(
        score_pertinence=score_pertinence,
        score_clarte=score_clarte,
        score_coherence=score_coherence,
        score_maitrise_technique=score_maitrise_technique,
        score_soft_skills=score_soft_skills,
        score_argumentation=score_argumentation,
        commentaires_ia=commentaires_ia,
        forces=forces,
        faiblesses=faiblesses,
        synthese=synthese,
        transcription_complete=transcript,
        date_entretien=datetime.now(timezone.utc),
    )

    evaluation_dict = evaluation.model_dump()
    evaluation_id = evaluation_dict.get("id")

    try:
        await db.candidats.update_one(
            {"email": candidat_email},
            {
                "$push": {"evaluations": evaluation_dict},
                "$setOnInsert": {
                    "nom": candidat_nom,
                    "email": candidat_email,
                    "telephone": None,
                    "cv_url": None,
                    "competences": [],
                    "created_at": datetime.now(timezone.utc),
                },
            },
            upsert=True,
        )
        logger.info(
            "Évaluation persistée dans MongoDB pour %s (id=%s, scores: p=%.1f c=%.1f co=%.1f mt=%.1f ss=%.1f a=%.1f)",
            candidat_email,
            evaluation_id,
            score_pertinence,
            score_clarte,
            score_coherence,
            score_maitrise_technique,
            score_soft_skills,
            score_argumentation,
        )
        return evaluation_id
    except Exception as e:
        logger.error("Échec persistence MongoDB (évaluation) pour %s : %s", candidat_email, str(e))
        return None


# ---------------------------------------------------------------------------
# Évaluation LLM seule (conservée pour la rétrocompatibilité)
# ---------------------------------------------------------------------------

async def _llm_evaluate(transcript: str) -> dict[str, Any]:
    """
    Appelle le LLM Groq pour évaluer la transcription.

    Retourne un dict avec : score_pertinence, score_clarte, score_coherence,
    commentaires_ia.
    """
    if not transcript or not transcript.strip():
        return {}

    llm = build_llm()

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

    async with llm.chat(chat_ctx=chat_ctx) as stream:
        chunks: list[str] = []
        async for chunk in stream:
            delta = getattr(chunk, "delta", None)
            if delta is not None:
                content = getattr(delta, "content", None)
                if isinstance(content, str) and content:
                    chunks.append(content)

    llm_raw_text = "".join(chunks).strip()

    try:
        parsed_json = json.loads(_extract_json_object(llm_raw_text))
        return {
            "score_pertinence": float(parsed_json.get("score_pertinence", 5.0)),
            "score_clarte": float(parsed_json.get("score_clarte", 5.0)),
            "score_coherence": float(parsed_json.get("score_coherence", 5.0)),
            "commentaires_ia": str(parsed_json.get("commentaires_ia", "")),
        }
    except Exception as e:
        logger.warning("Parsing JSON LLM échoué : %s. Raw text: %.200s", str(e), llm_raw_text)
        return {}


# ---------------------------------------------------------------------------
# Déclencheur d'évaluation en arrière-plan
# ---------------------------------------------------------------------------

def evaluate_interaction_background(
    *,
    participant_identity: str,
    transcript: str,
    background_tasks: Any = None,
) -> None:
    """
    Déclenche l'évaluation hybride en arrière-plan.

    Ne bloque jamais le flux vocal principal (STT/LLM/TTS).

    Args:
        participant_identity: identifiant du candidat
        transcript: transcription complète
        background_tasks: objet BackgroundTasks (FastAPI) ou None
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

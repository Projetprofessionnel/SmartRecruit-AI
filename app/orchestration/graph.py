"""
Graphe d'orchestration multi-agents LangGraph pour le pipeline de recrutement.

Flux :
  node_sourcing
       ↓
  node_matching
       ↓
  should_interview (routeur conditionnel)
       ↓                    ↓
  node_prepare_interview    node_reject_candidate
       ↓                    ↓
      END                  END

  Note : node_evaluation est un nœud autonome, déclenché séparément
  par POST /orchestrator/evaluate-transcript ou POST /interview/end
  une fois la transcription récoltée. Il n'est plus chaîné
  automatiquement après node_prepare_interview.

Chaque nœud est une coroutine asynchrone qui lit et écrit dans RecruitmentState.
"""

from __future__ import annotations

import asyncio
import logging
import os
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from langgraph.graph import StateGraph, END
from langgraph.graph.state import CompiledStateGraph

from app.orchestration.state import RecruitmentState
from app.agents.sourcing_agent import process_pdf_cv, StructuredCV
from app.agents.matching_agent import upsert_cv_embedding, match_job_description
from app.evaluation.nlp_evaluator import get_evaluator, EvaluationScores
from app.config.database import get_database
from app.config.vector_db import build_chroma_client

logger = logging.getLogger("smartrecrut-orchestrator")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_room_name(candidat_id: str, suffix: str = "interview") -> str:
    """Génère un nom de salle LiveKit unique et déterministe pour le candidat."""
    short_id = candidat_id.replace("-", "")[:12]
    return f"recrut-{short_id}-{suffix}"


def _generate_livekit_token(
    identity: str,
    room_name: str,
    participant_name: str,
) -> Optional[str]:
    """
    Génère un jeton JWT LiveKit pour le participant.
    Retourne None si les variables d'environnement LiveKit sont absentes.
    """
    api_key = os.getenv("LIVEKIT_API_KEY")
    api_secret = os.getenv("LIVEKIT_API_SECRET")

    if not api_key or not api_secret:
        logger.warning("LiveKit non configuré (LIVEKIT_API_KEY/SECRET manquants).")
        return None

    try:
        from livekit.api import AccessToken
        from livekit.api.access_token import VideoGrants

        token = (
            AccessToken(api_key, api_secret)
            .with_identity(identity)
            .with_name(participant_name)
            .with_grants(
                VideoGrants(
                    room_join=True,
                    room=room_name,
                    can_publish=True,
                    can_subscribe=True,
                )
            )
        )
        jwt = token.to_jwt()
        logger.info("Jeton LiveKit généré pour %s dans %s", identity, room_name)
        return jwt
    except Exception as e:
        logger.error("Échec génération jeton LiveKit : %s", str(e))
        return None


def _make_initial_state(
    *,
    cv_text: str = "",
    job_description: str = "",
    email: str = "",
    nom: str = "",
) -> RecruitmentState:
    """Construit un RecruitmentState initial avec les valeurs par défaut."""
    return RecruitmentState(
        candidat_id=None,
        email=email,
        nom=nom,
        cv_text=cv_text,
        job_description=job_description,
        matching_score=0.0,
        is_shortlisted=False,
        room_name=None,
        livekit_token=None,
        interview_token=None,
        transcript=None,
        evaluation_scores=None,
        decision_status="SOURCED",
        error=None,
    )


# ---------------------------------------------------------------------------
# Nœud 1 : Sourcing — Extraction et enregistrement du CV
# ---------------------------------------------------------------------------

async def node_sourcing(state: RecruitmentState) -> Dict[str, Any]:
    """
    Parse le CV PDF, enregistre le profil dans MongoDB et vectorise dans ChromaDB.

    Lit depuis l'état :
      - cv_text : texte brut extrait du PDF (ou chemin vers le PDF via state)
      - job_description : texte de la fiche de poste

    Écrit dans l'état :
      - candidat_id, email, nom, decision_status = "SOURCED"
      - error si échec
    """
    logger.info("=== NŒUD SOURCING ===")

    cv_text = state.get("cv_text", "")
    job_description = state.get("job_description", "")

    if not cv_text:
        return {**state, "error": "cv_text is empty, cannot source.", "decision_status": "SOURCED"}

    # Si cv_text est en réalité un chemin de fichier PDF, on l'extrait
    # (permet de passer un Path en entrée, ex: "/tmp/uploaded_cv.pdf")
    cv_source: str = cv_text
    structured: StructuredCV

    # Vérifie si cv_text est un chemin de fichier existant (PDF ou TXT)
    candidate_path = Path(cv_text)
    if candidate_path.exists() and candidate_path.is_file():
        logger.info("Traitement du fichier PDF depuis le chemin : %s", candidate_path)
        cv_source, structured = await process_pdf_cv(candidate_path)
    else:
        # cv_text est déjà le texte brut → on le structure directement
        from app.agents.sourcing_agent import extract_structured_cv_from_text
        structured = await extract_structured_cv_from_text(cv_text)

    nom = structured.nom or "Candidat"
    email = structured.email or f"cv-{uuid.uuid4().hex[:10]}@inconnu.local"
    competences = structured.competences

    # Enregistrement dans MongoDB
    db = get_database()
    candidat_uuid = uuid.uuid4()

    try:
        existing = await db.candidats.find_one({"email": email})

        if existing is None:
            result = await db.candidats.insert_one({
                "uuid": str(candidat_uuid),
                "nom": nom,
                "email": email,
                "telephone": None,
                "cv_url": None,
                "competences": competences,
                "created_at": __import__("datetime").datetime.utcnow(),
                "evaluations": [],
            })
            candidat_oid = str(result.inserted_id)
            logger.info("Candidat créé dans MongoDB : %s (%s)", nom, email)
        else:
            candidat_oid = str(existing["_id"])
            existing_uuid = existing.get("uuid")
            candidat_uuid = uuid.UUID(existing_uuid) if existing_uuid else uuid.uuid4()
            await db.candidats.update_one(
                {"_id": existing["_id"]},
                {"$set": {"competences": competences, "uuid": str(candidat_uuid)}},
            )
            logger.info("Candidat existant mis à jour : %s (%s)", nom, email)

        # Vectorisation dans ChromaDB
        await upsert_cv_embedding(
            cv_text=cv_source,
            nom=nom,
            email=email,
            cv_url=str(candidate_path) if candidate_path.exists() and candidate_path.is_file() else None,
            candidat_id=candidat_uuid,
            client=None,
        )

    except Exception as e:
        logger.exception("Erreur lors du sourcing MongoDB/ChromaDB")
        return {
            **state,
            "error": f"Sourcing failed: {str(e)}",
            "decision_status": "SOURCED",
        }

    return {
        **state,
        "candidat_id": candidat_oid,
        "email": email,
        "nom": nom,
        "cv_text": cv_source,
        "job_description": job_description,
        "decision_status": "SOURCED",
        "error": None,
    }


# ---------------------------------------------------------------------------
# Nœud 2 : Matching sémantique
# ---------------------------------------------------------------------------

async def node_matching(state: RecruitmentState) -> Dict[str, Any]:
    """
    Calcule le score de similarité cosinus entre le CV du candidat
    et la fiche de poste via ChromaDB / sentence-transformers.

    Seuil de shortlist : matching_score >= 0.60

    Écrit dans l'état :
      - matching_score, is_shortlisted, decision_status = "MATCHED"
    """
    logger.info("=== NŒUD MATCHING ===")

    cv_text = state.get("cv_text", "")
    job_description = state.get("job_description", "")

    if not cv_text or not job_description:
        return {
            **state,
            "matching_score": 0.0,
            "is_shortlisted": False,
            "decision_status": "MATCHED",
            "error": "cv_text or job_description is empty.",
        }

    try:
        candidates_found = await match_job_description(
            jd_text=job_description,
            top_k=5,
            client=None,
        )

        # Cherche le candidat courant dans les résultats
        email = state.get("email", "")
        candidat_id = state.get("candidat_id", "")
        score = 0.0

        for mc in candidates_found:
            # Correspondance par email ou par candidat_id
            if (mc.email and mc.email == email) or (mc.candidat_id and mc.candidat_id == candidat_id):
                score = mc.score_cosinus
                logger.info(
                    "Matching trouvé pour %s : score=%.4f",
                    mc.nom or email,
                    score,
                )
                break
        else:
            # Fallback : on prend le top score comme approximation
            if candidates_found:
                score = candidates_found[0].score_cosinus
                logger.info(
                    "Matching fallback (top result) : score=%.4f",
                    score,
                )

    except Exception as e:
        logger.exception("Erreur lors du matching sémantique")
        return {
            **state,
            "matching_score": 0.0,
            "is_shortlisted": False,
            "decision_status": "MATCHED",
            "error": f"Matching failed: {str(e)}",
        }

    is_shortlisted = score >= 0.60

    return {
        **state,
        "matching_score": round(score, 4),
        "is_shortlisted": is_shortlisted,
        "decision_status": "MATCHED",
        "error": None,
    }


# ---------------------------------------------------------------------------
# Routeur conditionnel : aiguille vers entretien ou rejet
# ---------------------------------------------------------------------------

def should_interview(state: RecruitmentState) -> str:
    """
    Routeur conditionnel LangGraph.

    Retourne :
      - "node_prepare_interview" si is_shortlisted == True
      - "node_reject_candidate"  si is_shortlisted == False
    """
    if state.get("is_shortlisted", False) and not state.get("error"):
        logger.info("Route → node_prepare_interview (shortlisté)")
        return "node_prepare_interview"
    logger.info("Route → node_reject_candidate (non retenu)")
    return "node_reject_candidate"


# ---------------------------------------------------------------------------
# Nœud 3A : Préparation de l'entretien vocal (LiveKit)
# ---------------------------------------------------------------------------

async def node_prepare_interview(state: RecruitmentState) -> Dict[str, Any]:
    """
    Génère la salle LiveKit, le jeton JWT, et prépare le contexte
    dynamique du candidat pour Professeur Penpen.

    Transition directe vers LiveKit : un token de session d'entretien
    (interview_token) est généré et lié au candidat dans MongoDB.

    Écrit dans l'état :
      - room_name, livekit_token, decision_status = "READY_FOR_INTERVIEW"
    """
    logger.info("=== NŒUD PREPARE INTERVIEW ===")

    candidat_id = state.get("candidat_id", "")
    nom = state.get("nom", "Candidat")
    email = state.get("email", "")

    if not candidat_id:
        return {
            **state,
            "room_name": None,
            "livekit_token": None,
            "decision_status": "READY_FOR_INTERVIEW",
            "error": "candidat_id is required to prepare interview.",
        }

    try:
        # 1) Génère un nom de salle unique
        room_name = _make_room_name(candidat_id)

        # 2) Construit l'identity et génère le jeton
        identity = f"candidat-{candidat_id[:8]}" if candidat_id else f"candidat-{uuid.uuid4().hex[:8]}"
        livekit_token = _generate_livekit_token(
            identity=identity,
            room_name=room_name,
            participant_name=nom,
        )

        # 3) Persiste le statut "READY_FOR_INTERVIEW" dans MongoDB
        if candidat_id:
            try:
                db = get_database()
                from bson import ObjectId
                if ObjectId.is_valid(candidat_id):
                    await db.candidats.update_one(
                        {"_id": ObjectId(candidat_id)},
                        {
                            "$set": {
                                "decision_status": "READY_FOR_INTERVIEW",
                                "livekit_room": room_name,
                                "livekit_token": livekit_token or "",
                                "interview_token": livekit_token or "",
                            }
                        },
                    )
            except Exception as e:
                logger.warning("Impossible de persister le statut READY_FOR_INTERVIEW : %s", str(e))

    except Exception as e:
        logger.exception("Erreur lors de la préparation de l'entretien")
        return {
            **state,
            "room_name": None,
            "livekit_token": None,
            "decision_status": "READY_FOR_INTERVIEW",
            "error": f"Interview preparation failed: {str(e)}",
        }

    return {
        **state,
        "room_name": room_name,
        "livekit_token": livekit_token,
        "decision_status": "READY_FOR_INTERVIEW",
        "error": None,
    }


# ---------------------------------------------------------------------------
# Nœud 3B : Rejet du candidat (matching insuffisant)
# ---------------------------------------------------------------------------

async def node_reject_candidate(state: RecruitmentState) -> Dict[str, Any]:
    """
    Marque le candidat comme non retenu et persiste dans MongoDB.

    Écrit dans l'état :
      - decision_status = "REJECTED_LOW_SCORE"
    """
    logger.info("=== NŒUD REJECT CANDIDATE ===")

    candidat_id = state.get("candidat_id", "")
    matching_score = state.get("matching_score", 0.0)

    if candidat_id:
        try:
            db = get_database()
            from bson import ObjectId
            if ObjectId.is_valid(candidat_id):
                await db.candidats.update_one(
                    {"_id": ObjectId(candidat_id)},
                    {
                        "$set": {
                            "decision_status": "REJECTED_LOW_SCORE",
                            "matching_score": matching_score,
                        }
                    },
                )
                logger.info(
                    "Candidat %s rejeté (score=%.4f) — statut persisté dans MongoDB.",
                    candidat_id,
                    matching_score,
                )
        except Exception as e:
            logger.warning("Impossible de persister le rejet : %s", str(e))

    return {
        **state,
        "decision_status": "REJECTED_LOW_SCORE",
        "error": None,
    }


# ---------------------------------------------------------------------------
# Nœud 4 : Évaluation finale ML
# ---------------------------------------------------------------------------

async def node_evaluation(state: RecruitmentState) -> Dict[str, Any]:
    """
    Reçoit la transcription de l'entretien vocal, appelle le module
    d'évaluation NLP/ML (CustomMLEvaluator) et enregistre le rapport
    final dans MongoDB.

    Écrit dans l'état :
      - evaluation_scores, decision_status = "EVALUATED"
    """
    logger.info("=== NŒUD EVALUATION ===")

    transcript = state.get("transcript")
    candidat_id = state.get("candidat_id", "")
    nom = state.get("nom", "Candidat")
    email = state.get("email", "")

    if not transcript or not transcript.strip():
        return {
            **state,
            "evaluation_scores": None,
            "decision_status": "EVALUATED",
            "error": "No transcript provided for evaluation.",
        }

    evaluator = get_evaluator()

    try:
        # L'inférence est asynchrone — elle peut être ML ou heuristique
        result_dict = await evaluator.evaluate_transcript(transcript)

        if not isinstance(result_dict, dict):
            raise ValueError(f"Unexpected evaluation result type: {type(result_dict)}")

        # Extrait les 6 scores
        scores: Dict[str, float] = {
            "score_pertinence": float(result_dict.get("score_pertinence", 5.0)),
            "score_clarte": float(result_dict.get("score_clarte", 5.0)),
            "score_coherence": float(result_dict.get("score_coherence", 5.0)),
            "score_maitrise_technique": float(result_dict.get("score_maitrise_technique", 5.0)),
            "score_soft_skills": float(result_dict.get("score_soft_skills", 5.0)),
            "score_argumentation": float(result_dict.get("score_argumentation", 5.0)),
        }

        forces = result_dict.get("forces", [])
        faiblesses = result_dict.get("faiblesses", [])
        synthese = result_dict.get("synthese", "")

        # Persiste l'évaluation dans MongoDB
        evaluation_doc = {
            "id": str(uuid.uuid4()),
            "score_pertinence": scores["score_pertinence"],
            "score_clarte": scores["score_clarte"],
            "score_coherence": scores["score_coherence"],
            "score_maitrise_technique": scores["score_maitrise_technique"],
            "score_soft_skills": scores["score_soft_skills"],
            "score_argumentation": scores["score_argumentation"],
            "commentaires_ia": "",
            "forces": forces,
            "faiblesses": faiblesses,
            "synthese": synthese,
            "decision": "En attente",
            "decision_date": None,
            "decision_commentaire": None,
            "transcription_complete": transcript,
            "date_entretien": __import__("datetime").datetime.utcnow(),
        }

        if candidat_id:
            try:
                db = get_database()
                from bson import ObjectId
                if ObjectId.is_valid(candidat_id):
                    await db.candidats.update_one(
                        {"_id": ObjectId(candidat_id)},
                        {
                            "$push": {"evaluations": evaluation_doc},
                            "$set": {"decision_status": "EVALUATED"},
                        },
                    )
                    logger.info(
                        "Évaluation persistée pour candidat %s (moyenne=%.2f)",
                        candidat_id,
                        sum(scores.values()) / 6,
                    )
            except Exception as e:
                logger.warning("Impossible de persister l'évaluation : %s", str(e))

    except Exception as e:
        logger.exception("Erreur lors de l'évaluation NLP/ML")
        return {
            **state,
            "evaluation_scores": None,
            "decision_status": "EVALUATED",
            "error": f"Evaluation failed: {str(e)}",
        }

    return {
        **state,
        "evaluation_scores": scores,
        "decision_status": "EVALUATED",
        "error": None,
    }


# ---------------------------------------------------------------------------
# Construction du graphe LangGraph
# ---------------------------------------------------------------------------

def build_recruitment_graph() -> CompiledStateGraph:
    """
    Construit et retourne le StateGraph compilé du pipeline de recrutement.

    Le graphe est réentrant : chaque appel à .ainvoke() crée une nouvelle
    exécution avec son propre état.

    Nœuds :
      node_sourcing          → Extraction PDF, MongoDB, ChromaDB
      node_matching          → Similarité cosinus CV ↔ JD
      should_interview       → Routeur conditionnel
      node_prepare_interview → Salle LiveKit + jeton
      node_reject_candidate  → Rejet + persistance
      node_evaluation        → Inférence NLP/ML + rapport final

    Usage :
        graph = build_recruitment_graph()
        final_state = await graph.ainvoke(initial_state)
    """
    # Crée le graphe typé avec RecruitmentState
    workflow = StateGraph(RecruitmentState)

    # ── Enregistrement des nœuds ──────────────────────────────────
    workflow.add_node("node_sourcing", node_sourcing)
    workflow.add_node("node_matching", node_matching)
    workflow.add_node("node_prepare_interview", node_prepare_interview)
    workflow.add_node("node_reject_candidate", node_reject_candidate)
    workflow.add_node("node_evaluation", node_evaluation)

    # ── Arêtes ─────────────────────────────────────────────────────
    workflow.set_entry_point("node_sourcing")

    workflow.add_edge("node_sourcing", "node_matching")

    # Routeur conditionnel après le matching
    workflow.add_conditional_edges(
        "node_matching",
        should_interview,
        {
            "node_prepare_interview": "node_prepare_interview",
            "node_reject_candidate": "node_reject_candidate",
        },
    )

    # Le nœud de rejet termine le flux
    workflow.add_edge("node_reject_candidate", END)

    # Après la préparation d'entretien → fin (l'évaluation est déclenchée
    # plus tard par POST /interview/end une fois la transcription récoltée)
    workflow.add_edge("node_prepare_interview", END)

    # L'évaluation (si appelée séparément) termine le flux
    workflow.add_edge("node_evaluation", END)

    # Compilation
    compiled = workflow.compile()
    logger.info("Graphe d'orchestration compilé avec succès (6 nœuds).")
    return compiled


# ---------------------------------------------------------------------------
# Singleton du graphe compilé (prêt à l'emploi)
# ---------------------------------------------------------------------------

_recruitment_graph: Optional[CompiledStateGraph] = None


def get_recruitment_graph() -> "CompiledStateGraph":
    """
    Retourne le singleton du graphe compilé.

    L'instanciation est lazy et thread-safe (GIL).
    """
    global _recruitment_graph
    if _recruitment_graph is None:
        _recruitment_graph = build_recruitment_graph()
    return _recruitment_graph

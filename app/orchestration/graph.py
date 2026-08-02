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
from app.agents.matching_agent import build_matching_profile, upsert_cv_embedding, match_job_description, SHORTLIST_THRESHOLD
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
    
    Inclut un RoomAgentDispatch pour que le worker 'SmartRecruitAI'
    rejoigne automatiquement la room et commence l'entretien.
    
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
        logger.info(
            "Jeton LiveKit généré pour %s dans %s",
            identity, room_name,
        )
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

    # Identifiant unique du CV : email + nom du fichier (permet plusieurs CVs par personne)
    cv_filename = str(candidate_path.name) if candidate_path.exists() and candidate_path.is_file() else None
    cv_lookup_key = cv_filename or email

    try:
        # Cherche un candidat existant avec le meme email ET le meme fichier CV
        existing = None
        if cv_filename:
            existing = await db.candidats.find_one({"email": email, "cv_filename": cv_filename})
        if existing is None:
            existing = await db.candidats.find_one({"email": email})

        if existing is None:
            candidat_doc = {
                "uuid": str(candidat_uuid),
                "nom": nom,
                "email": email,
                "telephone": structured.telephone,
                "cv_url": cv_filename,
                "cv_filename": cv_filename,
                "cv_text": cv_source,  # texte brut du CV pour le contexte agent
                "competences": competences,
                "profil": structured.profil,
                "experience_years": structured.experience_years,
                "diplomes": structured.diplomes,
                "certifications": structured.certifications,
                "langues": structured.langues,
                "centres_interet": structured.centres_interet,
                "localisation": structured.localisation,
                "experiences": structured.experiences,
                "created_at": __import__("datetime").datetime.utcnow(),
                "evaluations": [],
            }
            result = await db.candidats.insert_one(candidat_doc)
            candidat_oid = str(result.inserted_id)
            logger.info("Candidat créé dans MongoDB : %s (%s) [%s]", nom, email, cv_filename)
        else:
            # Candidat existant avec le meme email : on cree un NOUVEAU document
            # pour ne pas ecraser le CV precedent (CVs multiples par personne)
            candidat_doc = {
                "uuid": str(uuid.uuid4()),  # toujours un UUID frais
                "nom": nom,
                "email": email,
                "telephone": structured.telephone,
                "cv_url": cv_filename,
                "cv_filename": cv_filename,
                "cv_text": cv_source,  # texte brut du CV pour le contexte agent
                "competences": competences,
                "profil": structured.profil,
                "experience_years": structured.experience_years,
                "diplomes": structured.diplomes,
                "certifications": structured.certifications,
                "langues": structured.langues,
                "centres_interet": structured.centres_interet,
                "localisation": structured.localisation,
                "experiences": structured.experiences,
                "created_at": __import__("datetime").datetime.utcnow(),
                "evaluations": [],
            }
            result = await db.candidats.insert_one(candidat_doc)
            candidat_oid = str(result.inserted_id)
            candidat_uuid = uuid.UUID(candidat_doc["uuid"])
            logger.info("Nouveau CV ajouté pour candidat existant : %s (%s) [%s]", nom, email, cv_filename)

        # Construction du matching_text (profil optimisé pour l'embedding)
        structured_experiences_graph: list[str] = getattr(structured, "experiences", [])
        exp_list_graph: list[dict[str, str]] = []
        for exp in structured_experiences_graph:
            if isinstance(exp, str):
                exp_list_graph.append({"poste": exp, "description": "", "entreprise": ""})
            elif isinstance(exp, dict):
                exp_list_graph.append(exp)

        candidat_profile_graph = {
            "profil": structured.profil or "",
            "competences": competences or [],
            "experiences": exp_list_graph,
            "diplomes": structured.diplomes or [],
            "certifications": structured.certifications or [],
        }
        matching_text_graph = build_matching_profile(candidat_profile_graph)

        # Vectorisation dans ChromaDB (non-bloquante : si elle échoue, le pipeline continue)
        try:
            await upsert_cv_embedding(
                cv_text=cv_source,
                matching_text=matching_text_graph,
                nom=nom,
                email=email,
                cv_url=str(candidate_path) if candidate_path.exists() and candidate_path.is_file() else None,
                candidat_id=candidat_uuid,
                competences=competences,
                client=None,
            )
        except Exception as chroma_err:
            logger.warning(
                "ChromaDB upsert échoué (non bloquant) : %s. "
                "Le matching sémantique sera indisponible.",
                str(chroma_err),
            )

    except Exception as e:
        logger.exception("Erreur lors du sourcing MongoDB")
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
    et la fiche de poste via sentence-transformers.

    Stratégie (par ordre de priorité) :
      1. Similarité directe CV_text ↔ JD_text (toujours disponible, fiable)
      2. ChromaDB match_job_description (enrichi MongoDB + scores des autres CVs)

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

    score = 0.0

    # ── Stratégie 1 : similarité directe CV ↔ JD (la plus fiable) ──────
    try:
        from app.agents.matching_agent import compute_cosine_similarity
        score = await asyncio.to_thread(compute_cosine_similarity, cv_text, job_description)
        logger.info(
            "Matching direct CV ↔ JD : score=%.4f (len_cv=%d, len_jd=%d)",
            score,
            len(cv_text),
            len(job_description),
        )
    except Exception as e:
        logger.warning("Matching direct échoué : %s. Fallback ChromaDB.", str(e))

    # ── Stratégie 2 : enrichissement ChromaDB (pour shortlist et traçabilité) ──
    try:
        candidates_found = await match_job_description(
            jd_text=job_description,
            top_k=5,
            client=None,
        )

        # Cherche le candidat courant dans les résultats
        email = state.get("email", "")
        candidat_id = state.get("candidat_id", "")
        chroma_score = 0.0

        for mc in candidates_found:
            if (mc.email and mc.email == email) or (mc.candidat_id and mc.candidat_id == candidat_id):
                chroma_score = mc.score_cosinus
                break
        else:
            if candidates_found:
                chroma_score = candidates_found[0].score_cosinus

        # Si le score direct est plus fiable (non nul) on le garde,
        # sinon on prend celui de ChromaDB
        if score == 0.0 and chroma_score > 0.0:
            score = chroma_score
            logger.info("Matching ChromaDB fallback : score=%.4f", score)
        elif score > 0.0 and chroma_score > 0.0:
            # On moyenne les deux pour lisser (poids 70% direct, 30% ChromaDB)
            direct_score = score  # sauvegarde pour le log
            score = round(direct_score * 0.7 + chroma_score * 0.3, 4)
            logger.info("Matching combiné (direct %.4f × 0.7 + chroma %.4f × 0.3) = %.4f", direct_score, chroma_score, score)

    except Exception as e:
        logger.warning("Matching ChromaDB échoué (non bloquant) : %s", str(e))

    # ── Aucun score trouvé → 0.0 ──
    if score == 0.0:
        logger.warning("Aucun score de matching obtenu (direct + ChromaDB)")

    is_shortlisted = score >= SHORTLIST_THRESHOLD
    final_score = round(score, 4)

    # Persistance du score en base : le frontend recharge la shortlist
    # via GET /candidats — sans cette écriture, le score serait perdu
    # après un rechargement de page (affiché 0.0%).
    candidat_id = state.get("candidat_id", "")
    if candidat_id:
        try:
            db = get_database()
            from bson import ObjectId
            if ObjectId.is_valid(candidat_id):
                await db.candidats.update_one(
                    {"_id": ObjectId(candidat_id)},
                    {
                        "$set": {
                            "matching_score": final_score,
                            "is_shortlisted": is_shortlisted,
                        }
                    },
                )
                logger.info(
                    "matching_score persisté pour %s : %.4f (shortlisted=%s)",
                    candidat_id, final_score, is_shortlisted,
                )
        except Exception as e:
            logger.warning("Impossible de persister matching_score : %s", str(e))

    return {
        **state,
        "matching_score": final_score,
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
# Nœud 4 : Évaluation finale via RAG Few-Shot
# ---------------------------------------------------------------------------

async def node_evaluation(state: RecruitmentState) -> Dict[str, Any]:
    """
    Reçoit la transcription de l'entretien vocal, appelle l'agent d'évaluation
    RAG Few-Shot (evaluation_agent) et enregistre le rapport final dans MongoDB.

    L'agent utilise ChromaDB pour trouver les 3 cas étalonnés les plus similaires
    à chaque question, et le LLM évalue la réponse du candidat par comparaison
    à ces références (Few-Shot prompting).

    Écrit dans l'état :
      - evaluation_scores, decision_status = "EVALUATED"
    """
    logger.info("=== NŒUD EVALUATION (RAG Few-Shot) ===")

    transcript = state.get("transcript")
    email = state.get("email", "")

    if not transcript or not transcript.strip():
        return {
            **state,
            "evaluation_scores": None,
            "decision_status": "EVALUATED",
            "error": "No transcript provided for evaluation.",
        }

    participant_identity = email or "candidat-inconnu"

    try:
        from app.agents.evaluation_agent import evaluate_interview

        eval_id = await evaluate_interview(
            transcript=transcript,
            participant_identity=participant_identity,
        )

        if eval_id is None:
            logger.warning("L'évaluation RAG Few-Shot n'a pas produit d'ID.")
            return {
                **state,
                "evaluation_scores": {
                    "score_pertinence": 5.0,
                    "score_clarte": 5.0,
                    "score_coherence": 5.0,
                    "score_maitrise_technique": 5.0,
                    "score_soft_skills": 5.0,
                    "score_argumentation": 5.0,
                },
                "decision_status": "EVALUATED",
                "error": "Evaluation RAG returned None",
            }

        # On lit l'évaluation depuis MongoDB pour l'avoir dans le state
        try:
            db = get_database()
            candidat = await db.candidats.find_one({"email": participant_identity})
            if candidat and candidat.get("evaluations"):
                latest_eval = candidat["evaluations"][-1]
                scores = {
                    "score_pertinence": float(latest_eval.get("score_pertinence", 5.0)),
                    "score_clarte": float(latest_eval.get("score_clarte", 5.0)),
                    "score_coherence": float(latest_eval.get("score_coherence", 5.0)),
                    "score_maitrise_technique": float(latest_eval.get("score_maitrise_technique", 5.0)),
                    "score_soft_skills": float(latest_eval.get("score_soft_skills", 5.0)),
                    "score_argumentation": float(latest_eval.get("score_argumentation", 5.0)),
                }
                logger.info(
                    "Évaluation RAG Few-Shot terminée. Scores: p=%.1f c=%.1f co=%.1f mt=%.1f ss=%.1f a=%.1f",
                    scores["score_pertinence"], scores["score_clarte"],
                    scores["score_coherence"], scores["score_maitrise_technique"],
                    scores["score_soft_skills"], scores["score_argumentation"],
                )
                return {
                    **state,
                    "evaluation_scores": scores,
                    "decision_status": "EVALUATED",
                    "error": None,
                }
        except Exception as read_err:
            logger.warning("Impossible de lire l'évaluation depuis MongoDB: %s", str(read_err))

    except Exception as e:
        logger.exception("Erreur lors de l'évaluation RAG Few-Shot")
        return {
            **state,
            "evaluation_scores": None,
            "decision_status": "EVALUATED",
            "error": f"Evaluation RAG failed: {str(e)}",
        }

    return {
        **state,
        "evaluation_scores": None,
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

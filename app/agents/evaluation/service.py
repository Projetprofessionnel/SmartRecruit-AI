"""
Service d'évaluation RAG Few-Shot d'un entretien complet.

Extrait de l'ancien ``app/agents/evaluation_agent.py`` : le flux principal
(garde de ré-exécution, indexation RAG, extraction Q/R, évaluation
parallèle bornée par sémaphore, agrégation, synthèse LLM et persistance
MongoDB) est isolé ici. Les symboles publics sont réexportés par le module
canonique ``app.agents.evaluation_agent`` pour la rétrocompatibilité.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from datetime import datetime, timezone
from typing import Any, Optional

from app.agents.evaluation.candidat_resolution import resolve_candidat_doc
from app.agents.evaluation.prompts import evaluate_single_qa, generate_synthese
from app.agents.evaluation.types import (
    EvaluationReport,
    QuestionEvaluation,
    _normalize_recommandation,
)
from app.config.database import get_database

logger = logging.getLogger("smartrecrut-ai-agent")

# Garde de déclenchement unique (anti-double exécution).
# L'évaluation peut être déclenchée depuis 3 chemins (/interview/end,
# /evaluate-background, /evaluate-transcript). Un verrou asyncio PAR CANDIDAT,
# détenu pendant toute la durée de l'évaluation, garantit qu'une seule tâche
# évalue un même candidat.
_eval_task_locks: dict[str, asyncio.Lock] = {}


def _get_candidate_eval_lock(identity: str) -> asyncio.Lock:
    """Retourne (et crée au besoin) le verrou asyncio de l'identité candidat."""
    key = (identity or "").strip()
    lock = _eval_task_locks.get(key)
    if lock is None:
        lock = asyncio.Lock()
        _eval_task_locks[key] = lock
    return lock


async def evaluate_interview(
    *,
    transcript: str,
    participant_identity: str,
) -> Optional[str]:
    """
    Évalue un entretien complet via l'approche RAG Few-Shot.

    Flux :
    1. Garantit que les benchmarks sont indexés dans ChromaDB.
    2. Extrait les paires Q/R de la transcription.
    3. Pour chaque paire : recherche RAG + évaluation LLM Few-Shot.
    4. Agrège les scores et génère la synthèse globale.
    5. Persiste le rapport complet dans MongoDB.

    Args:
        transcript: Transcription complète de l'entretien LiveKit.
        participant_identity: Identifiant du candidat.

    Returns:
        L'ID de l'évaluation créée, ou None si échec.
    """
    lock = _get_candidate_eval_lock(participant_identity)
    async with lock:
        return await _evaluate_interview_locked(
            transcript=transcript,
            participant_identity=participant_identity,
        )


async def _evaluate_interview_locked(
    *,
    transcript: str,
    participant_identity: str,
) -> Optional[str]:
    """
    Corps de l'évaluation (exécuté sous le verrou candidat).

    La garde de ré-exécution ne vérifie que les états terminaux
    (``EVALUATED`` / ``done``) pour éviter de re-évaluer un candidat déjà
    traité lors d'une exécution antérieure.
    """
    try:
        guard_doc = await resolve_candidat_doc(participant_identity)
        if guard_doc is not None:
            guard_status = guard_doc.get("evaluation_status")
            guard_decision = guard_doc.get("decision_status")
            if guard_decision == "EVALUATED" or guard_status == "done":
                logger.info(
                    "evaluate_interview: déjà évalué pour %s "
                    "(decision_status=%s, evaluation_status=%s) — skip",
                    participant_identity, guard_decision, guard_status,
                )
                return None
    except Exception as guard_err:
        logger.debug("Garde de ré-exécution échouée (non bloquant): %s", guard_err)

    # ── 1) Indexation des benchmarks ──────────────────────────────
    try:
        from app.services.eval_rag_service import ensure_benchmarks_indexed

        indexed = ensure_benchmarks_indexed()
        if not indexed:
            logger.warning(
                "Indexation des benchmarks RAG indisponible au premier essai. "
                "Nouvelle tentative forcée..."
            )
            try:
                from app.services.eval_rag_service import (
                    index_benchmarks_in_chromadb,
                    load_benchmarks_from_disk,
                )
                benchmarks = load_benchmarks_from_disk()
                if benchmarks:
                    count = index_benchmarks_in_chromadb(benchmarks)
                    indexed = count > 0
                    if indexed:
                        logger.info(
                            "Nouvelle tentative d'indexation réussie : %d benchmarks.",
                            count,
                        )
            except Exception as retry_err:
                logger.warning("Retry indexation échoué : %s", str(retry_err)[:200])
        if not indexed:
            logger.warning(
                "Indexation des benchmarks RAG indisponible. "
                "L'évaluation se fera sans contexte Few-Shot."
            )
    except Exception as e:
        logger.warning("Échec indexation benchmarks : %s", str(e))

    # ── 2) Extraction Q/R ─────────────────────────────────────────
    from app.services.eval_rag_service import TOP_K, extract_qa_pairs

    qa_pairs = extract_qa_pairs(transcript)

    if not qa_pairs:
        logger.warning(
            "Aucune paire Q/R extraite de la transcription. "
            "Impossible d'évaluer un entretien vide."
        )
        return None

    logger.info("Évaluation RAG Few-Shot : %d paires Q/R à traiter.", len(qa_pairs))

    # ── 3) Évaluation de chaque question ──────────────────────────
    # Évaluations en parallèle avec un sémaphore pour limiter la charge
    # côté Gemini (rate limits) tout en réduisant le temps total.
    eval_concurrency = int(os.getenv("EVAL_CONCURRENCY", "3"))
    semaphore = asyncio.Semaphore(max(1, eval_concurrency))

    async def _evaluate_single_qa_bounded(qa: dict[str, str]) -> QuestionEvaluation:
        async with semaphore:
            return await evaluate_single_qa(
                question=qa["question"],
                reponse=qa["reponse"],
                rag_top_k=TOP_K,
            )

    logger.info(
        "Évaluation de %d paires Q/R en parallèle (concurrency=%d)...",
        len(qa_pairs), eval_concurrency,
    )
    evaluations = list(
        await asyncio.gather(
            *[_evaluate_single_qa_bounded(qa) for qa in qa_pairs]
        )
    )

    for i, eval_result in enumerate(evaluations):
        if eval_result.is_evaluated():
            logger.info(
                "  → Question %d/%d scores : p=%.1f c=%.1f co=%.1f mt=%.1f ss=%.1f a=%.1f | moyenne=%.1f",
                i + 1, len(qa_pairs),
                eval_result.score_pertinence,
                eval_result.score_clarte,
                eval_result.score_coherence,
                eval_result.score_maitrise_technique,
                eval_result.score_soft_skills,
                eval_result.score_argumentation,
                eval_result.moyenne(),
            )
        else:
            logger.warning(
                "  → Question %d/%d non évaluée (erreur LLM : %.80s)",
                i + 1, len(qa_pairs),
                eval_result.evaluation_error or "scores absents",
            )

    # ── 4) Agrégation et synthèse ─────────────────────────────────
    report = EvaluationReport(
        candidat_email=participant_identity.strip(),
        candidat_nom=participant_identity.strip(),
        evaluations=evaluations,
    )
    report.compute_averages()

    synthese_result = await generate_synthese(evaluations)
    report.synthese_globale = synthese_result.get("synthese_globale", "")
    report.forces_globales = synthese_result.get("forces_globales", [])
    report.faiblesses_globales = synthese_result.get("faiblesses_globales", [])
    report.recommandation_justification = synthese_result.get("recommandation_justification", "")

    # Normalisation de la recommandation vers l'une des 3 valeurs métier.
    raw_recommandation = str(synthese_result.get("recommandation", "") or "")
    report.recommandation = _normalize_recommandation(
        raw_recommandation,
        report.moyenne_generale,
    )

    if raw_recommandation and raw_recommandation.strip().lower() != report.recommandation.lower():
        logger.info(
            "Recommandation LLM normalisée : %r → %r",
            raw_recommandation,
            report.recommandation,
        )

    if not report.recommandation_justification.strip():
        report.recommandation_justification = (
            f"Decision basee sur la moyenne generale de {report.moyenne_generale:.2f}/10 "
            f"(pertinence {report.moyenne_pertinence:.1f}, clarte {report.moyenne_clarte:.1f}, "
            f"coherence {report.moyenne_coherence:.1f}, maitrise technique "
            f"{report.moyenne_maitrise_technique:.1f}, soft skills {report.moyenne_soft_skills:.1f}, "
            f"argumentation {report.moyenne_argumentation:.1f})."
        )

    logger.info(
        "Synthèse globale : moyenne=%.2f, recommandation=%s",
        report.moyenne_generale,
        report.recommandation,
    )

    # ── 5) Persistance MongoDB ────────────────────────────────────
    evaluation_dict = report.to_persist_dict(transcript)
    evaluation_id = evaluation_dict.get("id")

    try:
        db = get_database()

        candidat_doc = await resolve_candidat_doc(participant_identity)

        if candidat_doc is not None:
            candidat_email = candidat_doc.get("email") or participant_identity.strip()
            candidat_nom = candidat_doc.get("nom") or participant_identity.strip()
            candidat_oid = candidat_doc.get("_id")

            await db.candidats.update_one(
                {"_id": candidat_oid},
                {
                    "$push": {"evaluations": evaluation_dict},
                    "$set": {
                        "decision_status": "EVALUATED",
                        "evaluation_status": "done",
                        "evaluation_scores": {
                            "score_pertinence": round(report.moyenne_pertinence, 2),
                            "score_clarte": round(report.moyenne_clarte, 2),
                            "score_coherence": round(report.moyenne_coherence, 2),
                            "score_maitrise_technique": round(report.moyenne_maitrise_technique, 2),
                            "score_soft_skills": round(report.moyenne_soft_skills, 2),
                            "score_argumentation": round(report.moyenne_argumentation, 2),
                        },
                        "decision": report.recommandation,
                    },
                },
            )
            logger.info(
                "Rapport RAG Few-Shot persisté dans MongoDB pour %s (id=%s, "
                "moyennes : p=%.2f c=%.2f co=%.2f mt=%.2f ss=%.2f a=%.2f | général=%.2f)",
                candidat_email,
                evaluation_id,
                report.moyenne_pertinence,
                report.moyenne_clarte,
                report.moyenne_coherence,
                report.moyenne_maitrise_technique,
                report.moyenne_soft_skills,
                report.moyenne_argumentation,
                report.moyenne_generale,
            )
        else:
            # Fallback : candidat inconnu → on ne crée PAS de candidat fantôme.
            identity_clean = participant_identity.strip()
            is_hex_like = bool(re.fullmatch(r"[0-9a-fA-F]{6,}", identity_clean))
            is_email_like = "@" in identity_clean
            if is_hex_like and not is_email_like:
                logger.error(
                    "Évaluation abandonnée : identity %r irrésolvable (hex-like, "
                    "pas un email) — aucun candidat fantôme créé.",
                    identity_clean,
                )
                return None

            candidat_email = identity_clean
            candidat_nom = identity_clean

            await db.candidats.update_one(
                {"email": candidat_email},
                {
                    "$push": {"evaluations": evaluation_dict},
                    "$set": {
                        "decision_status": "EVALUATED",
                        "evaluation_scores": {
                            "score_pertinence": round(report.moyenne_pertinence, 2),
                            "score_clarte": round(report.moyenne_clarte, 2),
                            "score_coherence": round(report.moyenne_coherence, 2),
                            "score_maitrise_technique": round(report.moyenne_maitrise_technique, 2),
                            "score_soft_skills": round(report.moyenne_soft_skills, 2),
                            "score_argumentation": round(report.moyenne_argumentation, 2),
                        },
                        "decision": report.recommandation,
                    },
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
                "Rapport RAG Few-Shot persisté (candidat créé) pour %s (id=%s)",
                candidat_email,
                evaluation_id,
            )

        logger.info(
            "✓ ÉVALUATION TERMINÉE — candidat=%s (%s) | moyenne générale=%.2f/10 | "
            "recommandation=%s | scores: pertinence=%.1f, clarté=%.1f, cohérence=%.1f, "
            "maîtrise technique=%.1f, soft skills=%.1f, argumentation=%.1f | "
            "rapport id=%s",
            candidat_nom,
            candidat_email,
            report.moyenne_generale,
            report.recommandation,
            report.moyenne_pertinence,
            report.moyenne_clarte,
            report.moyenne_coherence,
            report.moyenne_maitrise_technique,
            report.moyenne_soft_skills,
            report.moyenne_argumentation,
            evaluation_id,
        )
        return evaluation_id

    except Exception as e:
        logger.error(
            "Échec de la persistence MongoDB du rapport pour %s : %s",
            participant_identity, str(e),
        )
        return None


def evaluate_interview_background(
    *,
    transcript: str,
    participant_identity: str,
    background_tasks: Any = None,
) -> None:
    """
    Déclenche l'évaluation RAG Few-Shot en arrière-plan.

    Compatible avec l'interface de l'ancienne fonction
    ``evaluate_interaction_background`` dans runner.py.

    Args:
        transcript: Transcription complète de l'entretien.
        participant_identity: Identifiant du candidat.
        background_tasks: FastAPI BackgroundTasks ou None.
    """
    if background_tasks is not None:
        background_tasks.add_task(
            evaluate_interview,
            transcript=transcript,
            participant_identity=participant_identity,
        )
        return

    asyncio.create_task(
        evaluate_interview(
            transcript=transcript,
            participant_identity=participant_identity,
        )
    )

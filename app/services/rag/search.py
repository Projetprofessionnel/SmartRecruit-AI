"""
Recherche sémantique des cas étalonnés pour le Few-Shot.

Extrait de l'ancien ``app/services/eval_rag_service.py`` : requête ChromaDB
sur la collection ``eval_benchmarks``, construction des ``BenchmarkCase`` et
filtrage par seuil de similarité pour produire un ``RagContext``.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from app.config.vector_db import get_chroma_client_and_collection
from app.services.rag.constants import (
    BENCHMARK_COLLECTION_NAME,
    RAG_SIMILARITY_THRESHOLD,
    TOP_K,
)
from app.services.rag.embeddings import build_embedding, distance_to_similarity
from app.services.rag.types import BenchmarkCase, RagContext

logger = logging.getLogger("smartrecrut-ai-agent")


def _safe_str(val: Any, default: str = "") -> str:
    """Extrait une chaîne depuis une valeur metadata ChromaDB."""
    if isinstance(val, str):
        return val
    if val is not None:
        return str(val)
    return default


def _safe_float(val: Any, default: float = 0.0) -> float:
    """Extrait un float depuis une valeur metadata ChromaDB."""
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        try:
            return float(val)
        except (ValueError, TypeError):
            pass
    return default


def search_similar_cases(
    question: str,
    top_k: int = TOP_K,
    answer: str = "",
) -> list[BenchmarkCase]:
    """
    Recherche les k cas étalonnés les plus similaires à une question donnée.

    L'embedding de requête est construit sur le même format que l'index
    (question + réponse) pour lever l'asymétrie index/requête.

    Returns:
        Liste des cas triés par similarité décroissante, vide si échec.
    """
    if not question or not question.strip():
        return []

    try:
        _, collection = get_chroma_client_and_collection(
            collection_name=BENCHMARK_COLLECTION_NAME,
        )

        if collection.count() == 0:
            logger.warning("Collection '%s' vide. Vérifie que l'indexation a eu lieu.", BENCHMARK_COLLECTION_NAME)
            return []

        if answer and answer.strip():
            query_text = f"Recruteur : {question}\nCandidat :\n{answer}"
        else:
            query_text = f"Recruteur : {question}"
        query_embedding = build_embedding(query_text)

        res = collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, collection.count()),
            include=["metadatas", "documents", "distances"],
        )

        raw_ids: list[str] = (res.get("ids") or [[]])[0]
        raw_metadatas: list[dict[str, Any]] = (res.get("metadatas") or [[]])[0]  # type: ignore[assignment]
        raw_documents: list[str] = (res.get("documents") or [[]])[0]
        raw_distances: list[float] = (res.get("distances") or [[]])[0]

        cases: list[BenchmarkCase] = []
        for i, bench_id in enumerate(raw_ids):
            md = raw_metadatas[i] if i < len(raw_metadatas) else {}
            doc_text = raw_documents[i] if i < len(raw_documents) else ""
            dist = raw_distances[i] if i < len(raw_distances) else 0.0

            # La référence est stockée dans les métadonnées (prioritaire),
            # avec fallback sur le document au format "Recruteur : ...\nCandidat : ...".
            reference_answer = _safe_str(md.get("reference_answer"))
            if not reference_answer and doc_text:
                if "Candidat :" in doc_text:
                    reference_answer = doc_text.split("Candidat :", 1)[1].strip()
                elif "\n" in doc_text:
                    reference_answer = doc_text.split("\n", 1)[1].strip()

            case = BenchmarkCase(
                id=bench_id,
                question=_safe_str(md.get("question")),
                reference_answer=reference_answer,
                scores={
                    "score_pertinence": _safe_float(md.get("score_pertinence")),
                    "score_clarte": _safe_float(md.get("score_clarte")),
                    "score_coherence": _safe_float(md.get("score_coherence")),
                    "score_maitrise_technique": _safe_float(md.get("score_maitrise_technique")),
                    "score_soft_skills": _safe_float(md.get("score_soft_skills")),
                    "score_argumentation": _safe_float(md.get("score_argumentation")),
                },
                justification=_safe_str(md.get("justification")),
                distance=float(dist),
                similarity=distance_to_similarity(dist),
            )
            cases.append(case)

        cases.sort(key=lambda c: c.similarity, reverse=True)

        logger.debug("Recherche RAG : %d cas trouvés pour la question (%.60s...)", len(cases), question)
        return cases

    except Exception as e:
        logger.error("Échec de la recherche RAG : %s", str(e))
        return []


def build_rag_context_for_question(
    question: str,
    top_k: int = TOP_K,
    answer: str = "",
) -> RagContext:
    """
    Construit le contexte RAG complet pour une question donnée.

    Applique ``RAG_SIMILARITY_THRESHOLD`` : seuls les cas avec similarité >=
    seuil sont inclus. Si aucun cas ne dépasse le seuil, le contexte est vide
    → le LLM évalue sans référence Few-Shot.
    """
    cases = search_similar_cases(question, top_k=top_k, answer=answer)

    if RAG_SIMILARITY_THRESHOLD > 0.0 and cases:
        kept = [c for c in cases if c.similarity >= RAG_SIMILARITY_THRESHOLD]
        if len(kept) < len(cases):
            logger.info(
                "Seuil de similarité %.2f : %d cas filtrés sur %d pour (%.60s...) "
                "(meilleure similarité = %.3f).",
                RAG_SIMILARITY_THRESHOLD,
                len(cases) - len(kept),
                len(cases),
                question,
                max(c.similarity for c in cases),
            )
        cases = kept
    elif RAG_SIMILARITY_THRESHOLD <= 0.0:
        logger.debug("Seuil de similarité désactivé (RAG_SIMILARITY_THRESHOLD <= 0).")

    return RagContext(
        question=question,
        similar_cases=cases,
    )

"""
Module canonique du service RAG Few-Shot pour l'évaluation des entretiens.

Point d'entrée historique du paquet ``app.services.rag``. La logique a été
réorganisée par responsabilité :

- ``constants``        → paramètres configurables et clés canoniques
- ``types``            → BenchmarkCase, RagContext
- ``embeddings``       → modèle d'embedding partagé et conversions
- ``benchmarks``       → chargement/indexation/purge des cas étalonnés
- ``search``           → recherche sémantique et construction du contexte
- ``qa_extraction``    → extraction des paires Q/R des transcriptions

Ce module réexporte les symboles publics pour conserver une compatibilité
totale avec les imports existants (``app.services.eval_rag_service``).
"""

from __future__ import annotations

from app.services.rag.benchmarks import (
    ensure_benchmarks_indexed,
    index_benchmarks_in_chromadb,
    load_benchmarks_from_disk,
)
from app.services.rag.constants import (
    BENCHMARK_COLLECTION_NAME,
    BENCHMARK_FILE,
    CHROMA_BATCH_SIZE,
    LEGACY_SCORE_KEYS,
    RAG_SIMILARITY_THRESHOLD,
    SCORE_KEYS,
    TOP_K,
)
from app.services.rag.qa_extraction import extract_qa_pairs
from app.services.rag.search import (
    build_rag_context_for_question,
    search_similar_cases,
)
from app.services.rag.types import BenchmarkCase, RagContext

__all__ = [
    "BENCHMARK_COLLECTION_NAME",
    "BENCHMARK_FILE",
    "BenchmarkCase",
    "CHROMA_BATCH_SIZE",
    "LEGACY_SCORE_KEYS",
    "RAG_SIMILARITY_THRESHOLD",
    "RagContext",
    "SCORE_KEYS",
    "TOP_K",
    "build_rag_context_for_question",
    "ensure_benchmarks_indexed",
    "extract_qa_pairs",
    "index_benchmarks_in_chromadb",
    "load_benchmarks_from_disk",
    "search_similar_cases",
]

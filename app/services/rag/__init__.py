"""Paquet du service RAG Few-Shot pour l'évaluation des entretiens."""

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

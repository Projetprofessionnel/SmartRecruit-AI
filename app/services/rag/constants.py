"""
Constantes du service RAG Few-Shot.

Extraits de l'ancien ``app/services/eval_rag_service.py`` pour centraliser
les paramètres configurables par l'environnement et les clés canoniques.
"""

from __future__ import annotations

import os
from pathlib import Path

# Collection ChromaDB dédiée aux cas étalonnés.
BENCHMARK_COLLECTION_NAME = "eval_benchmarks"

# Fichier source des cas étalonnés.
BENCHMARK_FILE = Path(__file__).resolve().parent.parent.parent.parent / "data" / "benchmarks" / "eval_benchmarks.json"

# Nombre de cas étalonnés à retourner par question (env: RAG_TOP_K).
TOP_K = int(os.getenv("RAG_TOP_K", "3"))

# Seuil de similarité : seuls les cas >= seuil sont injectés dans le prompt.
RAG_SIMILARITY_THRESHOLD = float(os.getenv("RAG_SIMILARITY_THRESHOLD", "0.80"))

# Nombre maximal de documents par appel collection.add().
# ChromaDB Cloud limite chaque requête add()/upsert() à 300 enregistrements ;
# on insère par lots de CHROMA_BATCH_SIZE pour rester sous la limite.
CHROMA_BATCH_SIZE = int(os.getenv("CHROMA_BATCH_SIZE", "250"))

# Clé des métadonnées de collection stockant le hash de la source.
BENCHMARK_HASH_META_KEY = "benchmark_source_hash"

# Ordre canonique des 6 critères d'évaluation.
SCORE_KEYS = (
    "score_pertinence",
    "score_clarte",
    "score_coherence",
    "score_maitrise_technique",
    "score_soft_skills",
    "score_argumentation",
)

# Clés historiques du fichier eval_benchmarks.json (mappées sur SCORE_KEYS).
LEGACY_SCORE_KEYS = (
    "pertinence",
    "clarte",
    "coherence",
    "maitrise_technique",
    "soft_skills",
    "capacite_argumentation",
)

"""
Préchargement paresseux des ressources lourdes du worker LiveKit.

Extrait de l'ancien ``app/config/context.py`` : préchargement du modèle
sentence-transformers, du client ChromaDB et de la connexion MongoDB pour
sortir ces initialisations coûteuses du chemin critique.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection as ChromaCollection
from sentence_transformers import SentenceTransformer

from app.config.database import get_database
from app.config.vector_db import CV_COLLECTION_NAME, get_cv_collection, get_shared_chroma_client

logger = logging.getLogger("smartrecrut-ai-agent")

# Cache global préchargé au démarrage du worker via prewarm.
# Un seul client ChromaDB par processus : on réutilise le singleton de
# app/config/vector_db.py. Un second PersistentClient sur le même
# répertoire verrouillerait le SQLite sous-jacent et provoquerait des
# déconnexions ChromaDB intermittentes.
_EMBEDDING_MODEL: Optional[SentenceTransformer] = None
_CHROMA_CLIENT: Optional[ClientAPI] = None
_CHROMA_COLLECTION: Optional[ChromaCollection] = None


def get_embedding_model() -> SentenceTransformer:
    """Retourne le modèle sentence-transformers préchargé (ou le charge)."""
    global _EMBEDDING_MODEL
    if _EMBEDDING_MODEL is None:
        logger.info("Preloading sentence-transformers model: all-MiniLM-L6-v2")
        _EMBEDDING_MODEL = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _EMBEDDING_MODEL


def get_chroma_resources() -> Tuple[ClientAPI, ChromaCollection]:
    """Retourne le client et la collection ChromaDB préchargés (ou les charge)."""
    global _CHROMA_CLIENT, _CHROMA_COLLECTION
    if _CHROMA_CLIENT is None:
        logger.info("Preloading ChromaDB client and collection...")
        _CHROMA_CLIENT = get_shared_chroma_client()
        _CHROMA_COLLECTION = get_cv_collection(
            client=_CHROMA_CLIENT,
            collection_name=CV_COLLECTION_NAME,
        )
    assert _CHROMA_CLIENT is not None
    assert _CHROMA_COLLECTION is not None
    return _CHROMA_CLIENT, _CHROMA_COLLECTION


def preload_embeddings_model() -> SentenceTransformer:
    """
    Précharge le modèle sentence-transformers dans le cache global.

    Appelée depuis le prewarm() du worker LiveKit pour éviter la latence
    au premier appel de build_candidate_context().
    """
    return get_embedding_model()


def preload_chroma() -> Tuple[ClientAPI, ChromaCollection]:
    """
    Précharge le client et la collection ChromaDB dans le cache global.

    Appelée depuis le prewarm() du worker LiveKit. Réutilise le singleton
    du processus (get_shared_chroma_client) au lieu de créer un nouveau
    PersistentClient.

    Returns:
        Tuple (client, collection), tous deux garantis non-None.
    """
    return get_chroma_resources()


def preload_mongodb() -> None:
    """
    Force l'initialisation de la connexion MongoDB via Motor.

    Appelée depuis le prewarm() du worker LiveKit pour que la première
    requête MongoDB ne subisse pas la latence de connexion.
    """
    logger.info("Preloading MongoDB connection...")
    get_database()


__all__ = [
    "get_chroma_resources",
    "get_embedding_model",
    "preload_chroma",
    "preload_embeddings_model",
    "preload_mongodb",
]

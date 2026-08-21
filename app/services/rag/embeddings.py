"""
Modèle d'embedding partagé du service RAG Few-Shot.

Extrait de l'ancien ``app/services/eval_rag_service.py`` : singleton lazy du
modèle sentence-transformers et génération des vecteurs normalisés (norme 1)
pour une conversion exacte distance L2 → similarité cosinus.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from app.utils.vector_utils import as_1d_float32_vector

logger = logging.getLogger("smartrecrut-ai-agent")

_MODEL: Optional[SentenceTransformer] = None


def _get_model() -> SentenceTransformer:
    """Retourne le modèle sentence-transformers (réutilise le préchargement)."""
    global _MODEL
    if _MODEL is None:
        try:
            from app.config.context import preload_embeddings_model
            _MODEL = preload_embeddings_model()
        except Exception:
            logger.info("Loading sentence-transformers model for RAG: all-MiniLM-L6-v2")
            _MODEL = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _MODEL


def build_embedding(text: str) -> np.ndarray:
    """
    Génère l'embedding d'un texte.

    Les vecteurs sont NORMALISÉS (norme 1) : avec l'espace L2 par défaut de
    ChromaDB, la distance retournée peut être convertie en similarité cosinus
    exacte via ``_distance_to_similarity``.
    """
    model = _get_model()
    vec = model.encode([text], normalize_embeddings=True, convert_to_numpy=True)[0]
    return as_1d_float32_vector(vec)


def distance_to_similarity(distance: float) -> float:
    """
    Convertit une distance L2 ChromaDB en similarité cosinus.

    Pour des vecteurs unitaires : ||u − v||² = 2 − 2·cos(u, v),
    donc cos(u, v) = 1 − d²/2.
    """
    similarity = 1.0 - (float(distance) ** 2) / 2.0
    return max(-1.0, min(1.0, similarity))

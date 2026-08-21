"""
Modèle d'embedding et similarité cosinus pour le matching sémantique.

Extrait de l'ancien ``app/agents/matching_agent.py`` : singleton lazy du
modèle sentence-transformers et calcul de similarité sur vecteurs 1D.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from app.utils.vector_utils import as_1d_float32_vector, cosine_similarity

logger = logging.getLogger("smartrecrut-ai-agent")

# Modèle d'embedding (singleton lazy).
_MODEL: Optional[SentenceTransformer] = None


def get_model() -> SentenceTransformer:
    """Retourne le modèle sentence-transformers, chargé une seule fois."""
    global _MODEL
    if _MODEL is None:
        logger.info("Loading sentence-transformers model: all-MiniLM-L6-v2")
        _MODEL = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _MODEL


def build_embedding(text: str) -> np.ndarray:
    """Encode un texte avec le modèle sentence-transformers."""
    if not text or not text.strip():
        return np.zeros(384, dtype=np.float32)
    model = get_model()
    vec = model.encode([text], normalize_embeddings=False, convert_to_numpy=True)[0]
    return as_1d_float32_vector(vec)


def compute_cosine_similarity(text_a: str, text_b: str) -> float:
    """
    Calcule la similarité cosinus entre DEUX TEXTES quelconques (CV et fiche
    de poste) en les encodant tous les deux.

    Returns:
        Le score COSINUS BRUT [0.0 – 1.0].
    """
    if not text_a or not text_b:
        return 0.0
    emb_a = build_embedding(text_a)
    emb_b = build_embedding(text_b)
    return cosine_similarity(emb_a, emb_b)

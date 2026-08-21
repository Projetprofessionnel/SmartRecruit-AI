"""
Utilitaires vectoriels partagés (numpy) entre les agents et services.

Ces fonctions étaient auparavant dupliquées dans ``app/agents/matching_agent.py``
et ``app/services/eval_rag_service.py``. Elles sont centralisées ici pour
garantir un comportement unique, sans modifier la sémantique des appelants.
"""

from __future__ import annotations

import numpy as np


def as_1d_float32_vector(value: np.ndarray) -> np.ndarray:
    """
    Normalise un vecteur numpy en vecteur 1D de type float32.

    Args:
        value: Vecteur de sortie du modèle d'embedding.

    Returns:
        Le vecteur aplati en 1D float32.
    """
    vector = np.asarray(value, dtype=np.float32)
    if vector.ndim != 1:
        vector = vector.reshape(-1)
    return vector


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    Calcule la similarité cosinus entre deux vecteurs.

    Rapporte ``0.0`` si l'un des deux vecteurs est de norme nulle.

    Args:
        a: Premier vecteur.
        b: Second vecteur.

    Returns:
        La similarité cosinus dans [-1.0, 1.0].
    """
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


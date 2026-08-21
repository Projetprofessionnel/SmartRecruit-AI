"""
Fixtures partagées de la suite de tests.

- ``fake_build_embedding`` : embedding déterministe (hash bag-of-words)
  pour éviter le chargement du vrai modèle sentence-transformers.
- ``patch_embeddings`` (autouse) : remplace tous les ``build_embedding``
  des agents/services par l'embedding déterministe.
- ``chroma_env`` : répertoire ChromaDB éphémère, unique par test.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

import numpy as np
import pytest

EMBEDDING_DIM = 384


def fake_build_embedding(text: str) -> np.ndarray:
    """
    Embedding déterministe : fréquence des tokens hachés par position.

    Deux textes partageant des tokens (ex: "python", "sql") produisent des
    vecteurs proches ; deux textes sans token commun sont quasi orthogonaux.
    """
    if not text or not text.strip():
        return np.zeros(EMBEDDING_DIM, dtype=np.float32)

    vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    tokens = re.findall(r"[a-zA-Z0-9À-ÿœŒæÆ]+", text.lower())
    for token in tokens:
        idx = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % EMBEDDING_DIM
        vec[idx] += 1.0

    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return vec


@pytest.fixture(autouse=True)
def patch_embeddings(monkeypatch: pytest.MonkeyPatch):
    """Remplace tous les ``build_embedding`` par l'embedding déterministe."""
    import app.agents.matching.embeddings as matching_embeddings
    import app.services.rag.embeddings as rag_embeddings

    monkeypatch.setattr(rag_embeddings, "build_embedding", fake_build_embedding)
    monkeypatch.setattr(matching_embeddings, "build_embedding", fake_build_embedding)
    yield


@pytest.fixture
def chroma_env(tmp_path: Any, monkeypatch: pytest.MonkeyPatch):
    """
    Répertoire ChromaDB éphémère (unique par test) et singleton réinitialisé.

    ``CHROMA_PERSIST_DIR`` est défini avant la création du client singleton,
    puis le client est réinitialisé après le test.
    """
    import app.config.vector_db as vector_db

    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "chroma"))
    # Force le mode LOCAL : si .env définit CHROMA_HOST, le client irait vers
    # un serveur ChromaDB distant et les tests se contamineraient entre eux.
    monkeypatch.delenv("CHROMA_HOST", raising=False)
    monkeypatch.delenv("CHROMA_API_KEY", raising=False)
    monkeypatch.delenv("CHROMA_TENANT", raising=False)
    monkeypatch.delenv("CHROMA_DATABASE", raising=False)
    vector_db.reset_chroma_client()
    yield
    vector_db.close_chroma_client()


@pytest.fixture
def no_mongo(monkeypatch: pytest.MonkeyPatch):
    """
    Neutralise MongoDB pour les tests qui ne doivent pas toucher au réseau.

    ``_enrich_from_mongodb`` interroge ``candidats.find_one`` ; avec cette
    fixture, la collection retourne toujours ``None`` (values ChromaDB).
    """

    class _NoDB:
        class candidats:
            @staticmethod
            async def find_one(query: dict) -> None:
                return None

    import app.agents.matching.matcher as matcher_mod

    monkeypatch.setattr(matcher_mod, "get_database", lambda: _NoDB())
    yield

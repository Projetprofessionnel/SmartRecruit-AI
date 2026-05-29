from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config.vector_db import CV_COLLECTION_NAME, get_cv_collection, build_chroma_client

logger = logging.getLogger("recruteur-agent")


@dataclass(frozen=True)
class MatchedCV:
    candidat_id: Optional[str]
    nom: Optional[str]
    email: Optional[str]
    cv_url: Optional[str]
    score_cosinus: float


# Lazy singleton model to avoid re-loading for each call.
_MODEL: Optional[SentenceTransformer] = None


def _get_model() -> SentenceTransformer:
    global _MODEL
    if _MODEL is None:
        logger.info("Loading sentence-transformers model: all-MiniLM-L6-v2")
        _MODEL = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _MODEL


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a_norm = np.linalg.norm(a)
    b_norm = np.linalg.norm(b)
    if a_norm == 0.0 or b_norm == 0.0:
        return 0.0
    return float(np.dot(a, b) / (a_norm * b_norm))


def _ensure_numpy_vector(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    if v.ndim != 1:
        v = v.reshape(-1)
    return v


def _build_embedding(text: str) -> np.ndarray:
    model = _get_model()
    vec = model.encode([text], normalize_embeddings=False, convert_to_numpy=True)[0]
    return _ensure_numpy_vector(vec)


def _metadata_value(metadata: object, key: str) -> Optional[str]:
    if not isinstance(metadata, dict):
        return None
    value = metadata.get(key)
    return value if isinstance(value, str) and value else None


async def upsert_cv_embedding(
    *,
    cv_text: str,
    nom: Optional[str],
    email: Optional[str],
    cv_url: Optional[str] = None,
    candidat_id: Optional[uuid.UUID] = None,
    client=None,
) -> str:
    """
    Vectorise un CV et l’insère (upsert) dans ChromaDB avec des métadonnées.

    Retour :
      - l'id Chroma utilisé (string)
    """
    if not cv_text or not cv_text.strip():
        raise ValueError("cv_text is required for embedding")

    collection = get_cv_collection(client=client, collection_name=CV_COLLECTION_NAME)

    embedding = _build_embedding(cv_text)

    # id stable: soit fourni par candidat_id, soit généré
    chroma_id = str(candidat_id) if candidat_id is not None else str(uuid.uuid4())

    metadata = {
        "nom": nom or "",
        "email": email or "",
        "cv_url": cv_url or "",
    }

    # Chroma attend une liste de vectors
    # "ids" => list[str]
    # "documents" optionnel ; on met le texte pour debug/inspection.
    try:
        # Pour être strict: on upsert via add en utilisant le même id.
        collection.upsert(
            ids=[chroma_id],
            embeddings=[embedding.tolist()],
            metadatas=[metadata],
            documents=[cv_text],
        )
    except Exception as e:
        logger.error("upsert_cv_embedding failed: %s", str(e))
        raise

    return chroma_id


async def match_cv_with_jd(
    jd_text: str,
    *,
    top_k: int = 5,
    client=None,
) -> list[MatchedCV]:
    """
    Vectorise la fiche de poste, interroge ChromaDB et retourne les CV les plus proches
    avec un score de similarité cosinus.

    NB: Chroma renvoie une distance selon sa métrique. Pour garantir le cosinus exact,
    on recalcule un score cosinus à partir des embeddings récupérés si possible.
    """
    if not jd_text or not jd_text.strip():
        raise ValueError("jd_text is required")

    collection = get_cv_collection(client=client, collection_name=CV_COLLECTION_NAME)

    query_embedding = _build_embedding(jd_text)

    # Requête Chroma:
    # where: aucun filtre pour l’instant
    # include: metadata/documents/distances
    res = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=top_k,
        include=["metadatas", "documents", "distances", "embeddings"],
    )

    # Chroma structure:
    # res["ids"][0] => list[str]
    # res["metadatas"][0] => list[dict]
    # res["distances"][0] => list[float]
    ids = (res.get("ids") or [[]])[0]
    metadatas = (res.get("metadatas") or [[]])[0]
    embeddings = (res.get("embeddings") or [[]])[0]

    out: list[MatchedCV] = []
    for i, chroma_id in enumerate(ids):
        md = metadatas[i] if i < len(metadatas) else {}
        cv_emb = embeddings[i] if i < len(embeddings) else None

        score = 0.0
        if isinstance(cv_emb, list):
            cv_vec = _ensure_numpy_vector(np.array(cv_emb, dtype=np.float32))
            score = _cosine_similarity(query_embedding, cv_vec)
        else:
            # fallback: Chroma distance (selon config). On ne fait pas de conversion fiable.
            # On garde un score à 0 si embeddings indisponibles.
            score = 0.0

        out.append(
            MatchedCV(
                candidat_id=chroma_id,
                nom=_metadata_value(md, "nom"),
                email=_metadata_value(md, "email"),
                cv_url=_metadata_value(md, "cv_url"),
                score_cosinus=float(score),
            )
        )

    # Tri sécurité: du plus proche au moins proche
    out.sort(key=lambda x: x.score_cosinus, reverse=True)
    return out

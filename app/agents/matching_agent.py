from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config.vector_db import CV_COLLECTION_NAME, get_cv_collection, build_chroma_client
from app.config.database import get_database

logger = logging.getLogger("smartrecrut-ai-agent")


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


def compute_cosine_similarity(text_a: str, text_b: str) -> float:
    """
    Calcule la similarité cosinus entre DEUX TEXTES quelconques
    (CV et fiche de poste) en les encodant tous les deux avec le modèle.

    Utile pour les appels où l'on ne peut pas compter sur les embeddings
    stockés dans ChromaDB.
    """
    if not text_a or not text_b:
        return 0.0
    emb_a = _build_embedding(text_a)
    emb_b = _build_embedding(text_b)
    return _cosine_similarity(emb_a, emb_b)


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
    Vectorise un CV et l'insère (upsert) dans ChromaDB avec des métadonnées.

    Retour :
      - l'id Chroma utilisé (string)
    """
    if not cv_text or not cv_text.strip():
        raise ValueError("cv_text is required for embedding")

    collection = get_cv_collection(client=client, collection_name=CV_COLLECTION_NAME)

    embedding = _build_embedding(cv_text)

    # id stable: soit fourni par candidat_id (uuid), soit généré
    chroma_id = str(candidat_id) if candidat_id is not None else str(uuid.uuid4())

    metadata = {
        "nom": nom or "",
        "email": email or "",
        "cv_url": cv_url or "",
    }

    try:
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


async def _enrich_from_mongodb(
    chroma_id: str,
    chroma_nom: Optional[str],
    chroma_email: Optional[str],
    chroma_cv_url: Optional[str],
) -> tuple[Optional[str], Optional[str], Optional[str], Optional[str]]:
    """
    Enrichit les métadonnées ChromaDB avec les données les plus récentes de MongoDB.

    On cherche par uuid (chroma_id) d'abord, puis par email en fallback.
    Retourne (candidat_oid_str, nom, email).
    """
    db = get_database()
    candidat_oid_str: Optional[str] = None
    nom = chroma_nom
    email = chroma_email
    cv_url = chroma_cv_url

    try:
        # Cherche par uuid (le chroma_id correspond au champ uuid du candidat)
        doc = await db.candidats.find_one({"uuid": chroma_id})
        if doc is None and chroma_email:
            # Fallback par email
            doc = await db.candidats.find_one({"email": chroma_email})

        if doc is not None:
            candidat_oid_str = str(doc["_id"])
            nom = doc.get("nom") or nom
            email = doc.get("email") or email
            cv_url = doc.get("cv_url") or cv_url
    except Exception as e:
        logger.warning("MongoDB enrichment skipped for chroma_id=%s: %s", chroma_id, str(e))

    return candidat_oid_str, nom, email, cv_url


async def match_job_description(
    jd_text: str,
    *,
    top_k: int = 5,
    client=None,
) -> list[MatchedCV]:
    """
    Vectorise la fiche de poste, interroge ChromaDB et retourne les CV les plus proches
    avec un score de similarité cosinus.

    Contrairement à l'ancienne version, cette fonction enrichit les résultats
    avec les données les plus récentes depuis MongoDB (Nom, Email, _id).

    IMPORTANT : ChromaDB peut ne pas retourner les embeddings stockés dans sa réponse.
    Dans ce cas, on recalcule le score en encodant le texte du document (cv_text)
    récupéré depuis ChromaDB. En dernier recours, on utilise la distance ChromaDB
    comme approximation.

    NB: Chroma renvoie une distance selon sa métrique. Pour garantir le cosinus exact,
    on recalcule un score cosinus à partir des embeddings récupérés si possible,
    ou on encode le texte du CV.
    """
    if not jd_text or not jd_text.strip():
        raise ValueError("jd_text is required")

    collection = get_cv_collection(client=client, collection_name=CV_COLLECTION_NAME)

    query_embedding = _build_embedding(jd_text)

    res = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=top_k,
        include=["metadatas", "documents", "distances", "embeddings"],
    )

    ids = (res.get("ids") or [[]])[0]
    metadatas = (res.get("metadatas") or [[]])[0]
    documents = (res.get("documents") or [[]])[0]
    embeddings = (res.get("embeddings") or [[]])[0]
    distances = (res.get("distances") or [[]])[0]

    out: list[MatchedCV] = []
    for i, chroma_id in enumerate(ids):
        md = metadatas[i] if i < len(metadatas) else {}
        doc_text = documents[i] if i < len(documents) else ""
        cv_emb = embeddings[i] if i < len(embeddings) else None
        dist = distances[i] if i < len(distances) else None

        score = 0.0

        # Stratégie 1 : utiliser l'embedding stocké (idéal)
        if isinstance(cv_emb, list) and len(cv_emb) > 0:
            try:
                cv_vec = _ensure_numpy_vector(np.array(cv_emb, dtype=np.float32))
                score = _cosine_similarity(query_embedding, cv_vec)
            except Exception as e:
                logger.warning("Embedding retrieval score failed for %s: %s", chroma_id, str(e))
                score = 0.0

        # Stratégie 2 : l'embedding n'a pas été retourné → encoder le texte du CV
        if score == 0.0 and doc_text and len(doc_text) > 20:
            try:
                doc_emb = _build_embedding(doc_text)
                score = _cosine_similarity(query_embedding, doc_emb)
            except Exception as e:
                logger.warning("Re-encode fallback failed for %s: %s", chroma_id, str(e))

        # Stratégie 3 : approximation via la distance ChromaDB (L2 → score)
        if score == 0.0 and dist is not None:
            # Conversion L2 → similarité approximative : 1 / (1 + L2)
            score = max(0.0, min(1.0, 1.0 / (1.0 + float(dist))))

        # Enrichissement depuis MongoDB
        candidat_oid_str, nom, email, cv_url = await _enrich_from_mongodb(
            chroma_id=chroma_id,
            chroma_nom=_metadata_value(md, "nom"),
            chroma_email=_metadata_value(md, "email"),
            chroma_cv_url=_metadata_value(md, "cv_url"),
        )

        out.append(
            MatchedCV(
                candidat_id=candidat_oid_str or chroma_id,  # priorité MongoDB _id
                nom=nom,
                email=email,
                cv_url=cv_url,
                score_cosinus=float(score),
            )
        )

    # Tri sécurité: du plus proche au moins proche
    out.sort(key=lambda x: x.score_cosinus, reverse=True)
    return out


# Alias rétrocompatible pour les anciens appelants
match_cv_with_jd = match_job_description

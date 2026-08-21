"""
Opérations de matching sémantique hybride (vectoriel + compétences).

Extrait de l'ancien ``app/agents/matching_agent.py`` : score hybride
dynamique, upsert d'embedding CV dans ChromaDB, enrichissement MongoDB et
interrogation de la shortlist.

Le score hybride est configurable via les variables d'environnement
(``.env``) :

- ``MATCHING_WEIGHT_VECTOR``      : poids de la similarité cosinus (défaut 0.7)
- ``MATCHING_WEIGHT_SKILLS``      : poids des compétences (défaut 0.3)
- ``MATCHING_SHORTLIST_THRESHOLD``: seuil d'entrée en shortlist (défaut 0.60)

Les deux poids sont normalisés par leur somme, donc leur valeur absolue
importe peu (ex. 70/30 équivaut à 0.7/0.3).
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from app.agents.matching.embeddings import build_embedding
from app.agents.matching.profile import (
    build_job_matching_profile,
    build_jd_profile_from_text,
    build_matching_profile,
)
from app.agents.matching.skills import (
    compute_skills_score,
    extract_skills_from_jd_text,
)
from app.config.database import get_database
from app.config.vector_db import CV_COLLECTION_NAME, get_cv_collection
from app.utils.vector_utils import as_1d_float32_vector, cosine_similarity

logger = logging.getLogger("smartrecrut-ai-agent")


def _env_float(name: str, default: float) -> float:
    """Lit un float depuis l'environnement avec fallback sur ``default``."""
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = float(raw.strip())
    except (TypeError, ValueError):
        logger.warning("%s invalide (%r) → utilisation de %.4f", name, raw, default)
        return default
    if value < 0.0:
        logger.warning("%s négatif (%r) → borné à 0.0", name, raw)
        return 0.0
    return value


# Poids du score hybride final — configurables via .env.
WEIGHT_VECTOR_RAW = _env_float("MATCHING_WEIGHT_VECTOR", 0.7)
WEIGHT_SKILLS_RAW = _env_float("MATCHING_WEIGHT_SKILLS", 0.3)

_WEIGHT_SUM = WEIGHT_VECTOR_RAW + WEIGHT_SKILLS_RAW
if _WEIGHT_SUM <= 0.0:
    logger.warning(
        "Somme des poids MATCHING_WEIGHT_VECTOR + MATCHING_WEIGHT_SKILLS = 0 "
        "→ retour aux valeurs par défaut (0.7 / 0.3)"
    )
    WEIGHT_VECTOR_RAW = 0.7
    WEIGHT_SKILLS_RAW = 0.3
    _WEIGHT_SUM = 1.0

# Poids normalisés (somme = 1) pour rester dans [0.0, 1.0].
WEIGHT_VECTOR = round(WEIGHT_VECTOR_RAW / _WEIGHT_SUM, 6)
WEIGHT_SKILLS = round(WEIGHT_SKILLS_RAW / _WEIGHT_SUM, 6)

# Seuil de shortlist (score hybride vectoriel + compétences) — configurable.
SHORTLIST_THRESHOLD = _env_float("MATCHING_SHORTLIST_THRESHOLD", 0.60)
SHORTLIST_THRESHOLD = min(1.0, SHORTLIST_THRESHOLD)

logger.info(
    "Matching config: WEIGHT_VECTOR=%.4f WEIGHT_SKILLS=%.4f SHORTLIST_THRESHOLD=%.4f",
    WEIGHT_VECTOR,
    WEIGHT_SKILLS,
    SHORTLIST_THRESHOLD,
)


@dataclass(frozen=True)
class MatchedCV:
    """Résultat du matching : identité du candidat et scores détaillés."""

    candidat_id: Optional[str]
    nom: Optional[str]
    email: Optional[str]
    cv_url: Optional[str]
    score_cosinus: float          # score hybride final dynamique [0.0 – 1.0]
    score_vectoriel: float = 0.0  # cosinus brut (sous-score, jamais aplati)
    score_skills: float = 0.0     # précision de couverture des compétences requises


def calculate_matching_score(
    *,
    raw_cosine: float,
    candidate_skills: list[str],
    required_skills: list[str],
) -> float:
    """
    Calcule le score final hybride [0.0 – 1.0], 100% dynamique.

    S_final = WEIGHT_VECTOR * cosinus_brut + WEIGHT_SKILLS * précision_compétences

    Les poids proviennent des variables d'environnement ``MATCHING_WEIGHT_*``
    et sont normalisés (somme = 1). Le score est borné à [0.0, 1.0] pour
    rester un pourcentage lisible, sans aplatir les différences entre
    candidats.
    """
    try:
        vector_score = float(raw_cosine)
    except (TypeError, ValueError) as e:
        logger.error("calculate_matching_score: raw_cosine invalide (%r) → 0.0 : %s", raw_cosine, e)
        vector_score = 0.0
    vector_score = max(0.0, min(1.0, vector_score))

    skills_score = compute_skills_score(candidate_skills, required_skills)
    final_score = WEIGHT_VECTOR * vector_score + WEIGHT_SKILLS * skills_score

    return round(float(max(0.0, min(1.0, final_score))), 4)


async def upsert_cv_embedding(
    *,
    cv_text: str,
    matching_text: str = "",
    nom: Optional[str] = None,
    email: Optional[str] = None,
    cv_url: Optional[str] = None,
    candidat_id: Optional[uuid.UUID] = None,
    competences: Optional[list[str]] = None,
    client=None,
) -> str:
    """
    Enregistre l'embedding d'un CV dans ChromaDB.

    Le document stocké est le ``matching_text`` (profil métier optimisé)
    s'il est fourni, sinon le texte brut du CV.

    Returns:
        L'identifiant ChromaDB utilisé.

    Raises:
        ValueError: si les textes sont vides.
    """
    if not cv_text and not matching_text:
        raise ValueError("cv_text or matching_text is required for embedding")

    document_to_store = matching_text.strip() if matching_text.strip() else cv_text.strip()
    if not document_to_store:
        raise ValueError("Cannot embed empty text")

    collection = get_cv_collection(client=client, collection_name=CV_COLLECTION_NAME)
    embedding = build_embedding(document_to_store)

    chroma_id = str(candidat_id) if candidat_id is not None else str(uuid.uuid4())

    # ChromaDB rejette les listes vides dans les métadonnées : la clé
    # "competences" n'est incluse que si la liste est non vide.
    metadata: dict[str, Any] = {
        "nom": nom or "",
        "email": email or "",
        "cv_url": cv_url or "",
        "document_type": "matching_profile" if matching_text.strip() else "raw_cv",
    }
    if competences:
        metadata["competences"] = competences

    try:
        collection.upsert(
            ids=[chroma_id],
            embeddings=[embedding.tolist()],
            metadatas=[metadata],
            documents=[document_to_store],
        )
        logger.info(
            "Upsert ChromaDB réussi: id=%s type=%s len=%d comp=%d",
            chroma_id,
            metadata["document_type"],
            len(document_to_store),
            len(metadata.get("competences", [])),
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
    Enrichit un résultat ChromaDB avec les données MongoDB du candidat.

    Returns:
        Tuple (candidat_oid_str, nom, email, cv_url).
    """
    db = get_database()
    candidat_oid_str: Optional[str] = None
    nom = chroma_nom
    email = chroma_email
    cv_url = chroma_cv_url

    try:
        doc = await db.candidats.find_one({"uuid": chroma_id})
        if doc is None and chroma_email:
            doc = await db.candidats.find_one({"email": chroma_email})
        if doc is not None:
            candidat_oid_str = str(doc["_id"])
            nom = doc.get("nom") or nom
            email = doc.get("email") or email
            cv_url = doc.get("cv_url") or cv_url
    except Exception as e:
        logger.warning("MongoDB enrichment skipped for chroma_id=%s: %s", chroma_id, str(e))

    return candidat_oid_str, nom, email, cv_url


def _metadata_value(metadata: object, key: str) -> Optional[str]:
    """Lit une valeur chaîne dans les métadonnées ChromaDB."""
    if not isinstance(metadata, dict):
        return None
    value = metadata.get(key)
    return value if isinstance(value, str) and value else None


async def match_job_description(
    jd_text: str,
    *,
    top_k: int = 5,
    client=None,
    jd_competences: Optional[list[str]] = None,
) -> list[MatchedCV]:
    """
    Interroge ChromaDB avec le profil de la fiche de poste et retourne la
    shortlist des CV les plus pertinents, triée par score décroissant.

    Args:
        jd_text: Texte de la fiche de poste (brut ou JSON structuré).
        top_k: Nombre de candidats à retourner.
        client: Client ChromaDB explicite (None = singleton).
        jd_competences: Compétences requises (sinon extraites du texte).

    Raises:
        ValueError: si ``jd_text`` est vide.
    """
    if not jd_text or not jd_text.strip():
        raise ValueError("jd_text is required")

    jd_query_text = jd_text
    jd_skills: list[str] = jd_competences or []
    try:
        jd_parsed = json.loads(jd_text)
        if isinstance(jd_parsed, dict):
            jd_query_text = build_job_matching_profile(jd_parsed)
            if not jd_skills:
                raw_skills = jd_parsed.get("competences_requises") or jd_parsed.get("competences") or []
                if isinstance(raw_skills, list):
                    jd_skills = [s for s in raw_skills if isinstance(s, str)]
                elif isinstance(raw_skills, str):
                    jd_skills = [raw_skills]
    except (json.JSONDecodeError, TypeError):
        jd_query_text = build_jd_profile_from_text(jd_text)
        if not jd_skills:
            jd_skills = extract_skills_from_jd_text(jd_text)

    logger.info("JD query text prepared: %d chars, %d required skills", len(jd_query_text), len(jd_skills))

    collection = get_cv_collection(client=client, collection_name=CV_COLLECTION_NAME)
    query_embedding = build_embedding(jd_query_text)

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

        raw_cosine = 0.0

        if isinstance(cv_emb, list) and len(cv_emb) > 0:
            try:
                cv_vec = as_1d_float32_vector(np.array(cv_emb, dtype=np.float32))
                raw_cosine = cosine_similarity(query_embedding, cv_vec)
            except Exception as e:
                logger.warning("Embedding retrieval score failed for %s: %s", chroma_id, str(e))

        if raw_cosine == 0.0 and doc_text and len(doc_text) > 20:
            try:
                doc_emb = build_embedding(doc_text)
                raw_cosine = cosine_similarity(query_embedding, doc_emb)
            except Exception as e:
                logger.warning("Re-encode fallback failed for %s: %s", chroma_id, str(e))

        if raw_cosine == 0.0 and dist is not None:
            raw_cosine = max(0.0, min(1.0, 1.0 / (1.0 + float(dist))))

        candidate_skills: list[str] = []
        if isinstance(md, dict):
            stored_skills = md.get("competences")
            if isinstance(stored_skills, list):
                candidate_skills = [s for s in stored_skills if isinstance(s, str)]
            elif isinstance(stored_skills, str):
                candidate_skills = [stored_skills]

        try:
            final_score = calculate_matching_score(
                raw_cosine=raw_cosine,
                candidate_skills=candidate_skills,
                required_skills=jd_skills,
            )
        except Exception as e:
            logger.error(
                "match_job_description: erreur calculate_matching_score pour %s "
                "(raw_cosine=%.4f, skills=%d) : %s",
                chroma_id, raw_cosine, len(candidate_skills), str(e),
            )
            raise

        vector_score = max(0.0, min(1.0, raw_cosine))
        skills_score = compute_skills_score(candidate_skills, jd_skills)

        candidat_oid_str, nom, email, cv_url = await _enrich_from_mongodb(
            chroma_id=chroma_id,
            chroma_nom=_metadata_value(md, "nom"),
            chroma_email=_metadata_value(md, "email"),
            chroma_cv_url=_metadata_value(md, "cv_url"),
        )

        out.append(
            MatchedCV(
                candidat_id=candidat_oid_str or chroma_id,
                nom=nom,
                email=email,
                cv_url=cv_url,
                score_cosinus=final_score,
                score_vectoriel=round(vector_score, 4),
                score_skills=round(skills_score, 4),
            )
        )

    out.sort(key=lambda x: x.score_cosinus, reverse=True)

    logger.info(
        "match_job_description: %d résultats (top score=%.4f, vec=%.4f, skills=%.4f)",
        len(out), out[0].score_cosinus if out else 0.0,
        out[0].score_vectoriel if out else 0.0, out[0].score_skills if out else 0.0,
    )

    return out


def compute_matching_score_direct(
    candidat: dict[str, Any],
    jd_competences: list[str],
    jd_text: str = "",
) -> float:
    """
    Calcule le score hybride direct entre un candidat structuré et une JD,
    sans passer par ChromaDB.
    """
    candidate_profile = build_matching_profile(candidat)

    if jd_text:
        try:
            jd_parsed = json.loads(jd_text)
            if isinstance(jd_parsed, dict):
                jd_profile = build_job_matching_profile(jd_parsed)
            else:
                jd_profile = jd_text
        except (json.JSONDecodeError, TypeError):
            jd_profile = jd_text
    else:
        jd_profile = jd_text

    if candidate_profile and jd_profile:
        emb_c = build_embedding(candidate_profile)
        emb_j = build_embedding(jd_profile)
        raw_cosine = cosine_similarity(emb_c, emb_j)
    else:
        raw_cosine = 0.0

    candidate_skills = candidat.get("competences") or []

    return calculate_matching_score(
        raw_cosine=raw_cosine,
        candidate_skills=candidate_skills,
        required_skills=jd_competences,
    )

"""
Agent de matching sémantique hybride (vectoriel + skills).

Refonte :
  - build_matching_profile(candidat_json)  → texte concentré métier pour l'embedding
  - build_job_matching_profile()           → texte concentré pour la fiche de poste
  - calculate_matching_score()             → score hybride recalibré [0.0 – 1.0]
  - upsert_cv_embedding()                  → stocke le matching_text dans ChromaDB
  - match_job_description()                → interroge ChromaDB avec le profil JD
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config.vector_db import CV_COLLECTION_NAME, get_cv_collection
from app.config.database import get_database

logger = logging.getLogger("smartrecrut-ai-agent")


# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

# Seuils pour le recalibrage min-max du score cosinus brut
# Ajustes pour le matching CV-JD inter-domaine (cosinus typique 0.40-0.65)
COSINE_LOWER_BOUND = 0.15  # en dessous → 0.0 apres recalibrage
COSINE_UPPER_BOUND = 0.65  # au dessus  → 1.0 apres recalibrage

# Poids du score hybride final
WEIGHT_VECTOR = 0.6
WEIGHT_SKILLS = 0.4

# Seuil de shortlist recalibre (score hybride vectoriel + competences)
SHORTLIST_THRESHOLD = 0.60


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MatchedCV:
    candidat_id: Optional[str]
    nom: Optional[str]
    email: Optional[str]
    cv_url: Optional[str]
    score_cosinus: float          # score hybride final recalibré [0.0 – 1.0]
    score_vectoriel: float = 0.0  # cosinus recalibré (sous-score)
    score_skills: float = 0.0     # Jaccard skills (sous-score)


# ---------------------------------------------------------------------------
# Modèle d'embedding (singleton lazy)
# ---------------------------------------------------------------------------

_MODEL: Optional[SentenceTransformer] = None


def _get_model() -> SentenceTransformer:
    global _MODEL
    if _MODEL is None:
        logger.info("Loading sentence-transformers model: all-MiniLM-L6-v2")
        _MODEL = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _MODEL


# ---------------------------------------------------------------------------
# Utilitaires vectoriels
# ---------------------------------------------------------------------------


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
    """Encode un texte avec le modèle sentence-transformers."""
    if not text or not text.strip():
        return np.zeros(384, dtype=np.float32)
    model = _get_model()
    vec = model.encode([text], normalize_embeddings=False, convert_to_numpy=True)[0]
    return _ensure_numpy_vector(vec)


# ---------------------------------------------------------------------------
# 1. Construction du profil textuel optimisé pour l'embedding
# ---------------------------------------------------------------------------


def build_matching_profile(candidat: dict[str, Any]) -> str:
    """
    Génère un texte concentré sur la valeur métier d'un candidat
    à partir de ses données structurées (profil, compétences, expériences).

    Ce texte est conçu pour produire un embedding de meilleure qualité
    que le texte brut du CV (bruit éliminé, focus sur l'adéquation).
    """
    profil = candidat.get("profil") or ""
    competences = candidat.get("competences") or []
    experiences = candidat.get("experiences") or []
    diplomes = candidat.get("diplomes") or []
    certifications = candidat.get("certifications") or []

    parts = [f"Profil: {profil}"]

    if competences:
        parts.append(f"Compétences clés: {', '.join(competences)}")

    if diplomes:
        parts.append(f"Diplômes: {' | '.join(diplomes)}")

    if certifications:
        parts.append(f"Certifications: {' | '.join(certifications)}")

    if experiences:
        parts.append("Expériences professionnelles:")
        for exp in experiences:
            if isinstance(exp, dict):
                poste = exp.get("poste") or ""
                desc = exp.get("description") or ""
                entreprise = exp.get("entreprise") or ""
                if poste and desc:
                    parts.append(f"- {poste} ({entreprise}): {desc}")
                elif poste:
                    parts.append(f"- {poste} ({entreprise})")
            elif isinstance(exp, str):
                parts.append(f"- {exp}")

    return "\n".join(parts)


def build_job_matching_profile(jd_structured: dict[str, Any]) -> str:
    """
    Génère un texte concentré pour la fiche de poste.

    Extrait les missions principales et les compétences requises
    pour produire un embedding ciblé.
    """
    titre = jd_structured.get("titre") or jd_structured.get("title") or ""
    missions = jd_structured.get("missions") or jd_structured.get("description") or ""
    competences_requises = jd_structured.get("competences_requises") or jd_structured.get("competences") or []
    profil_recherche = jd_structured.get("profil_recherche") or jd_structured.get("profil") or ""

    parts = [f"Poste: {titre}"]

    if profil_recherche:
        parts.append(f"Profil recherché: {profil_recherche}")

    parts.append("Missions:")
    if isinstance(missions, str):
        parts.append(missions)
    elif isinstance(missions, list):
        for m in missions:
            parts.append(f"- {m}")

    if competences_requises:
        if isinstance(competences_requises, list):
            parts.append(f"Compétences requises: {', '.join(competences_requises)}")
        elif isinstance(competences_requises, str):
            parts.append(f"Compétences requises: {competences_requises}")

    return "\n".join(parts)


def build_jd_profile_from_text(jd_text: str) -> str:
    """
    Reformate le texte brut de la fiche de poste en profil structuré
    pour maximiser la similarité cosinus avec les profils CV (même format).
    """
    lines = jd_text.strip().split("\n")

    titre = ""
    missions_lines: list[str] = []
    competences_lines: list[str] = []
    profil_lines: list[str] = []

    current_section = "header"

    mission_keywords = ["mission", "responsabilité", "activité", "tâche", "role", "fonction"]
    competence_keywords = ["compétence", "competence", "skill", "qualification", "prérequis", "exigence", "maîtrise"]
    profil_keywords = ["profil recherché", "profil", "formation", "diplôme", "expérience requise", "niveau"]

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        lower = stripped.lower()

        if any(kw in lower for kw in mission_keywords):
            current_section = "missions"
            continue
        if any(kw in lower for kw in competence_keywords):
            current_section = "competences"
            continue
        if any(kw in lower for kw in profil_keywords):
            current_section = "profil"
            continue

        # Nettoie les puces
        cleaned = re.sub(r"^[\s•\-–*●■▸›»\d+\.\s]+", "", stripped).strip()
        if not cleaned or len(cleaned) < 2:
            continue

        if current_section == "header" and not titre:
            titre = cleaned
            continue

        if current_section == "missions":
            missions_lines.append(cleaned)
        elif current_section == "competences":
            competences_lines.append(cleaned)
        elif current_section == "profil":
            profil_lines.append(cleaned)

    # Format structuré aligné avec build_matching_profile (profils CV)
    parts = [f"Poste: {titre}"]
    if profil_lines:
        parts.append(f"Profil: {' '.join(profil_lines)}")
    if missions_lines:
        parts.append("Missions: " + " ".join(missions_lines[:5]))
    if competences_lines:
        parts.append(f"Compétences clés: {', '.join(competences_lines)}")

    result = "\n".join(parts)
    logger.info("JD profile reformatted: %d chars (was %d)", len(result), len(jd_text))
    return result


def _extract_skills_from_jd_text(jd_text: str) -> list[str]:
    """
    Extraction heuristique des competences requises depuis le texte brut d'une fiche de poste.

    Cherche les sections 'Competences', 'Competences requises', 'Skills', 'Profil recherche'
    et extrait les mots-cles (lignes, puces, ou liste separee par virgules).
    """
    if not jd_text:
        return []

    lines = jd_text.split("\n")
    skills: list[str] = []
    in_skills_section = False
    skill_keywords = [
        "competence", "competences", "skills", "competences requises",
        "competences techniques", "profil recherche", "qualifications",
        "prerequis", "exigences", "requirements",
    ]

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        lower = stripped.lower()

        # Detecte le debut d'une section de competences
        if any(kw in lower for kw in skill_keywords):
            in_skills_section = True
            # Si la ligne contient deja des competences apres le titre (ex: "Competences: Python, SQL")
            for sep in [":", ":", "-"]:
                if sep in stripped:
                    after_sep = stripped.split(sep, 1)[-1].strip()
                    if after_sep and len(after_sep) > 2:
                        for item in re.split(r"[,;•●■]", after_sep):
                            item = item.strip().rstrip(".")
                            if item and len(item) > 1:
                                skills.append(item)
                        in_skills_section = False  # on a deja extrait
                    break
            continue

        # Detecte la fin de la section de competences
        if in_skills_section and any(
            kw in lower for kw in [
                "mission", "responsabilite", "formation", "diplome",
                "experience", "avantages", "salaire", "type de contrat",
                "pour postuler", "contact", "entreprise",
            ]
        ):
            in_skills_section = False
            continue

        # Extrait les competences dans la section
        if in_skills_section:
            # Nettoie les puces
            cleaned_line = re.sub(r"^[\s•\-–*●■▸›»\d+\.\s]+", "", stripped).strip()
            if cleaned_line and len(cleaned_line) > 1:
                # Split sur virgules si c'est une liste inline
                if "," in cleaned_line:
                    for item in re.split(r"[,;]", cleaned_line):
                        item = item.strip().rstrip(".")
                        if item and len(item) > 1:
                            skills.append(item)
                else:
                    skills.append(cleaned_line.rstrip("."))

    # Si l'extraction par section n'a rien donne, fallback par mots-cles techniques
    if not skills:
        skills = _extract_skills_keyword_fallback(jd_text)

    # Deduplication tout en preservant l'ordre
    seen = set()
    unique_skills = []
    for s in skills:
        s_lower = s.lower()
        if s_lower not in seen:
            seen.add(s_lower)
            unique_skills.append(s)

    logger.info(
        "Extraction heuristique JD: %d competences requises trouvees (%s...)",
        len(unique_skills),
        ", ".join(unique_skills[:5]),
    )
    return unique_skills


# Banque de mots-cles techniques courants par domaine (fallback si extraction section vide)
_TECH_KEYWORDS: list[str] = [
    # Data Science / ML
    "python", "r", "sql", "machine learning", "deep learning", "tensorflow",
    "pytorch", "scikit-learn", "pandas", "numpy", "spark", "hadoop",
    "statistique", "statistiques", "modélisation", "nlp", "computer vision",
    "data mining", "etl", "power bi", "tableau", "databricks", "mlflow",
    "airflow", "docker", "kubernetes", "git", "mlops", "data engineering",
    # Cloud / Big Data
    "aws", "azure", "gcp", "google cloud", "bigquery", "redshift", "snowflake",
    "dbt", "kafka", "terraform", "ci/cd", "linux", "bash",
    # Dev / General
    "java", "javascript", "typescript", "c++", "scala", "go", "rust",
    "api", "rest", "graphql", "microservices", "agile", "scrum",
    # Soft skills
    "communication", "travail d'équipe", "autonomie", "rigueur",
    "résolution de problèmes", "analyse", "synthèse",
]


def _extract_skills_keyword_fallback(jd_text: str) -> list[str]:
    """
    Fallback : scanne le texte JD pour trouver les mots-cles techniques
    connus. Utile quand le PDF n'a pas d'en-tetes de section standards.
    """
    if not jd_text:
        return []

    text_lower = jd_text.lower()
    found: list[str] = []
    for kw in _TECH_KEYWORDS:
        if kw in text_lower:
            found.append(kw)
    return found


# ---------------------------------------------------------------------------
# 2. Calcul du score de recouvrement des compétences (Jaccard)
# ---------------------------------------------------------------------------


def _compute_skills_jaccard(
    candidate_skills: list[str],
    required_skills: list[str],
) -> float:
    """
    Calcule le score de recouvrement des compétences via l'index de Jaccard.

    Jaccard = |intersection| / |union|
    Retourne un float dans [0.0, 1.0].
    """
    if not required_skills:
        return 0.0
    if not candidate_skills:
        return 0.0

    def _normalize(skills: list[str]) -> set[str]:
        normalized = set()
        for s in skills:
            s = s.lower().strip()
            import re
            s = re.sub(r"\s*\(.*?\)\s*", "", s).strip()
            if s:
                normalized.add(s)
        return normalized

    cand_set = _normalize(candidate_skills)
    req_set = _normalize(required_skills)

    intersection = cand_set & req_set
    union = cand_set | req_set

    if not union:
        return 0.0

    return len(intersection) / len(union)


# ---------------------------------------------------------------------------
# 3. Score hybride final recalibré
# ---------------------------------------------------------------------------


def calculate_matching_score(
    *,
    raw_cosine: float,
    candidate_skills: list[str],
    required_skills: list[str],
) -> float:
    """
    Calcule le score final hybride [0.0 – 1.0].

    S_vec (recalibré) :
      - raw_cosine est projeté de [COSINE_LOWER_BOUND, COSINE_UPPER_BOUND] → [0.0, 1.0]
      - raw_cosine < COSINE_LOWER_BOUND → 0.0
      - raw_cosine > COSINE_UPPER_BOUND → 1.0

    S_skills :
      - Index de Jaccard entre les compétences du candidat et celles requises.

    S_final = WEIGHT_VECTOR * S_vec + WEIGHT_SKILLS * S_skills
    """
    if raw_cosine <= COSINE_LOWER_BOUND:
        normalized_vector = 0.0
    elif raw_cosine >= COSINE_UPPER_BOUND:
        normalized_vector = 1.0
    else:
        normalized_vector = (raw_cosine - COSINE_LOWER_BOUND) / (COSINE_UPPER_BOUND - COSINE_LOWER_BOUND)

    skills_score = _compute_skills_jaccard(candidate_skills, required_skills)
    final_score = WEIGHT_VECTOR * normalized_vector + WEIGHT_SKILLS * skills_score

    return round(float(final_score), 4)


# ---------------------------------------------------------------------------
# 4. Upsert CV embedding dans ChromaDB (avec matching_text)
# ---------------------------------------------------------------------------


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
    if not cv_text and not matching_text:
        raise ValueError("cv_text or matching_text is required for embedding")

    document_to_store = matching_text.strip() if matching_text.strip() else cv_text.strip()
    if not document_to_store:
        raise ValueError("Cannot embed empty text")

    collection = get_cv_collection(client=client, collection_name=CV_COLLECTION_NAME)
    embedding = _build_embedding(document_to_store)

    chroma_id = str(candidat_id) if candidat_id is not None else str(uuid.uuid4())

    metadata: dict[str, Any] = {
        "nom": nom or "",
        "email": email or "",
        "cv_url": cv_url or "",
        "competences": competences or [],
        "document_type": "matching_profile" if matching_text.strip() else "raw_cv",
    }

    try:
        collection.upsert(
            ids=[chroma_id],
            embeddings=[embedding.tolist()],
            metadatas=[metadata],
            documents=[document_to_store],
        )
        logger.info(
            "Upsert ChromaDB réussi: id=%s type=%s len=%d comp=%d",
            chroma_id, metadata["document_type"], len(document_to_store), len(metadata["competences"]),
        )
    except Exception as e:
        logger.error("upsert_cv_embedding failed: %s", str(e))
        raise

    return chroma_id


# ---------------------------------------------------------------------------
# 5. Matching JD → ChromaDB avec score hybride
# ---------------------------------------------------------------------------


async def _enrich_from_mongodb(
    chroma_id: str,
    chroma_nom: Optional[str],
    chroma_email: Optional[str],
    chroma_cv_url: Optional[str],
) -> tuple[Optional[str], Optional[str], Optional[str], Optional[str]]:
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
            jd_skills = _extract_skills_from_jd_text(jd_text)

    logger.info("JD query text prepared: %d chars, %d required skills", len(jd_query_text), len(jd_skills))

    collection = get_cv_collection(client=client, collection_name=CV_COLLECTION_NAME)
    query_embedding = _build_embedding(jd_query_text)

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
                cv_vec = _ensure_numpy_vector(np.array(cv_emb, dtype=np.float32))
                raw_cosine = _cosine_similarity(query_embedding, cv_vec)
            except Exception as e:
                logger.warning("Embedding retrieval score failed for %s: %s", chroma_id, str(e))

        if raw_cosine == 0.0 and doc_text and len(doc_text) > 20:
            try:
                doc_emb = _build_embedding(doc_text)
                raw_cosine = _cosine_similarity(query_embedding, doc_emb)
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

        final_score = calculate_matching_score(
            raw_cosine=raw_cosine,
            candidate_skills=candidate_skills,
            required_skills=jd_skills,
        )

        normalized_vector = max(0.0, min(1.0, (raw_cosine - COSINE_LOWER_BOUND) / (COSINE_UPPER_BOUND - COSINE_LOWER_BOUND))) if COSINE_UPPER_BOUND > COSINE_LOWER_BOUND else raw_cosine
        skills_score = _compute_skills_jaccard(candidate_skills, jd_skills)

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
                score_vectoriel=round(normalized_vector, 4),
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


# Alias rétrocompatible
match_cv_with_jd = match_job_description


# ---------------------------------------------------------------------------
# 6. Fonction utilitaire pour le calcul direct (hors ChromaDB)
# ---------------------------------------------------------------------------


def compute_matching_score_direct(
    candidat: dict[str, Any],
    jd_competences: list[str],
    jd_text: str = "",
) -> float:
    """Score hybride direct entre un candidat structuré et une JD, sans ChromaDB."""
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
        emb_c = _build_embedding(candidate_profile)
        emb_j = _build_embedding(jd_profile)
        raw_cosine = _cosine_similarity(emb_c, emb_j)
    else:
        raw_cosine = 0.0

    candidate_skills = candidat.get("competences") or []

    return calculate_matching_score(
        raw_cosine=raw_cosine,
        candidate_skills=candidate_skills,
        required_skills=jd_competences,
    )


# ---------------------------------------------------------------------------
# 7. RETROCOMPATIBILITÉ : compute_cosine_similarity(text_a, text_b)
#    (appelée par graph.py - node_matching)
# ---------------------------------------------------------------------------


def compute_cosine_similarity(text_a: str, text_b: str) -> float:
    """
    Calcule la similarité cosinus entre DEUX TEXTES quelconques
    (CV et fiche de poste) en les encodant tous les deux avec le modèle.

    Identique à la fonction originale. Retourne le score COSINUS BRUT [0.0 – 1.0].
    """
    if not text_a or not text_b:
        return 0.0
    emb_a = _build_embedding(text_a)
    emb_b = _build_embedding(text_b)
    return _cosine_similarity(emb_a, emb_b)

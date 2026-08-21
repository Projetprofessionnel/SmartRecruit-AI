"""
Construction dynamique du contexte candidat pour l'agent vocal LiveKit.

Contrat :
- ``build_candidate_context(candidat_id, job_description)``
  -> ``CandidateDynamicContext``

Le contexte interroge MongoDB pour les données du candidat (nom,
compétences, expériences) et ChromaDB pour le score de matching et les
extraits CV pertinents, puis génère un prompt système enrichi pour le LLM.

Performance : toutes les connexions (MongoDB, ChromaDB, modèle d'embeddings)
sont préchargées en dehors du chemin critique (``app/config/preload.py``)
pour garantir < 300 ms.

Les symboles ``preload_embeddings_model``, ``preload_chroma`` et
``preload_mongodb`` sont réexportés ici pour conserver la compatibilité avec
le point d'entrée du worker (``entrypoints/worker/__main__.py``).
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from app.config.database import get_database
from app.config.preload import (
    get_chroma_resources,
    get_embedding_model,
    preload_chroma,
    preload_embeddings_model,
    preload_mongodb,
)

logger = logging.getLogger("smartrecrut-ai-agent")


@dataclass(frozen=True)
class CandidateDynamicContext:
    """Contexte dynamique complet d'un candidat, prêt à être injecté dans
    le prompt système de l'agent recruteur."""

    candidat_id: str
    nom: str
    email: str
    competences: list[str] = field(default_factory=list)
    cv_text: str = ""
    score_cosinus: float = 0.0
    extraits_pertinents: str = ""
    system_prompt_enrichi: str = ""

    @property
    def niveau_adéquation(self) -> str:
        """Libellé qualitatif du niveau de matching."""
        return _build_niveau_label(self.score_cosinus)


def _build_niveau_label(score_cosinus: float) -> str:
    """Retourne le libellé qualitatif associé à un score de matching."""
    if score_cosinus >= 0.85:
        return "Excellent"
    if score_cosinus >= 0.70:
        return "Très bon"
    if score_cosinus >= 0.50:
        return "Bon"
    if score_cosinus >= 0.30:
        return "Moyen"
    return "Faible"


async def _resolve_candidat_document(db, candidat_id: str) -> Optional[dict]:
    """
    Résout le document candidat MongoDB par ObjectId, uuid, puis email.

    Returns:
        Le document candidat, ou ``None`` si introuvable.
    """
    from bson import ObjectId

    try:
        if ObjectId.is_valid(candidat_id):
            doc = await db.candidats.find_one({"_id": ObjectId(candidat_id)})
            if doc is not None:
                return doc
    except Exception:
        pass

    doc = await db.candidats.find_one({"uuid": candidat_id})
    if doc is not None:
        return doc

    return await db.candidats.find_one({"email": candidat_id})


def _build_points_cles(competences: list[str], job_description: str) -> str:
    """
    Construit les points clés à vérifier pendant l'entretien.

    Basé sur les compétences détectées du candidat, ou en fallback sur
    les mots-clés de la fiche de poste (approche simplifiée sans spaCy
    pour la performance).
    """
    if competences:
        top_skills = competences[:5]
        return (
            "Points clés à vérifier pendant l'entretien :\n"
            + "\n".join(f"  • Valider ses compétences en {c}" for c in top_skills)
        )

    if job_description:
        stop_words = {
            "le", "la", "les", "des", "une", "est", "dans", "pour",
            "avec", "sur", "sont", "que", "qui",
        }
        keywords = re.findall(
            r"\b[A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ0-9\+#\.]{2,}\b",
            job_description[:2000],
        )
        filtered = [word for word in keywords if word.lower() not in stop_words][:5]
        if filtered:
            return (
                "Points clés à vérifier pendant l'entretien :\n"
                + "\n".join(f"  • Discuter de son expérience avec {w}" for w in filtered)
            )

    return ""


async def build_candidate_context(
    candidat_id: str,
    job_description: str,
) -> CandidateDynamicContext:
    """
    Construit le contexte dynamique enrichi pour un candidat donné.

    Étapes :
    1. Récupère les données du candidat dans MongoDB.
    2. Vectorise la fiche de poste et interroge ChromaDB pour le score de
       matching et les extraits pertinents du CV.
    3. Génère un ``system_prompt_enrichi`` pour le LLM incluant le rôle de
       l'agent, le nom du candidat, le niveau d'adéquation et les points
       clés à vérifier.
    """
    t0 = time.perf_counter()

    db = get_database()
    candidat_doc = await _resolve_candidat_document(db, candidat_id)

    nom = "Candidat"
    email = candidat_id
    competences: list[str] = []

    if candidat_doc is not None:
        nom = candidat_doc.get("nom") or nom
        email = candidat_doc.get("email") or email
        competences = candidat_doc.get("competences") or []
        candidate_uuid = candidat_doc.get("uuid", str(candidat_doc.get("_id", "")))
    else:
        candidate_uuid = candidat_id

    _, collection = get_chroma_resources()
    model = get_embedding_model()

    score_cosinus = 0.0
    cv_text_extrait = ""
    extraits_pertinents = ""

    try:
        jd_embedding = model.encode(
            [job_description],
            normalize_embeddings=False,
            convert_to_numpy=True,
        )[0]
        jd_embedding = np.asarray(jd_embedding, dtype=np.float32).reshape(-1)

        results = collection.query(
            query_embeddings=[jd_embedding.tolist()],
            n_results=min(5, collection.count()),
            include=["metadatas", "documents", "embeddings", "distances"],
        )

        ids_list = (results.get("ids") or [[]])[0]
        documents_list = (results.get("documents") or [[]])[0]
        embeddings_list = (results.get("embeddings") or [[]])[0]

        target_found = False
        for i, chroma_id in enumerate(ids_list):
            is_target = chroma_id == candidate_uuid
            if not is_target and candidat_doc is not None:
                is_target = chroma_id == str(candidat_doc.get("_id", ""))

            cv_emb = embeddings_list[i] if i < len(embeddings_list) else None
            cv_vec = None
            if isinstance(cv_emb, list):
                cv_vec = np.asarray(cv_emb, dtype=np.float32).reshape(-1)
                dot = float(np.dot(jd_embedding, cv_vec))
                norm_a = float(np.linalg.norm(jd_embedding))
                norm_b = float(np.linalg.norm(cv_vec))
                score = dot / (norm_a * norm_b) if norm_a > 0 and norm_b > 0 else 0.0
            else:
                score = 0.0

            if is_target:
                target_found = True
                score_cosinus = score
                if i < len(documents_list):
                    cv_text_extrait = documents_list[i] or ""

            if i < 3 and i < len(documents_list):
                doc_text = documents_list[i] or ""
                if doc_text:
                    snippet = doc_text[:200].replace("\n", " ").strip()
                    extraits_pertinents += f"\n  • CV #{i+1} (score: {score:.2f}): {snippet}..."

    except Exception as e:
        logger.error("ChromaDB query failed in build_candidate_context: %s", str(e))

    niveau = _build_niveau_label(score_cosinus)
    points_cles = _build_points_cles(competences, job_description)

    system_prompt_enrichi = (
        "=== PROFIL CANDIDAT ===\n"
        f"Nom : {nom}\n"
        f"Email : {email}\n"
        f"Niveau d'adéquation avec la fiche de poste : {niveau} (score: {score_cosinus:.2f})\n"
        + (f"Compétences détectées : {', '.join(competences)}\n" if competences else "")
        + (f"\n{points_cles}\n" if points_cles else "")
        + (f"\nExtrait du CV :\n{cv_text_extrait[:800]}\n" if cv_text_extrait else "")
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000
    logger.info(
        "build_candidate_context terminé en %.1f ms pour candidat=%s (score=%.3f)",
        elapsed_ms,
        nom,
        score_cosinus,
    )

    return CandidateDynamicContext(
        candidat_id=candidat_id,
        nom=nom,
        email=email,
        competences=competences,
        cv_text=cv_text_extrait,
        score_cosinus=score_cosinus,
        extraits_pertinents=extraits_pertinents,
        system_prompt_enrichi=system_prompt_enrichi,
    )


__all__ = [
    "CandidateDynamicContext",
    "build_candidate_context",
    "preload_chroma",
    "preload_embeddings_model",
    "preload_mongodb",
]

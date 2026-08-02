"""
Construction dynamique du contexte candidat pour l'agent vocal LiveKit.

Contrat :
- build_candidate_context(candidat_id, job_description) -> CandidateDynamicContext
- Interroge MongoDB pour les données candidat (nom, compétences, expériences)
- Interroge ChromaDB pour le score de matching et les extraits CV pertinents
- Génère un prompt système enrichi pour le LLM (Groq/Llama-3)

Performance : toutes les connexions (MongoDB, ChromaDB, modèle d'embeddings)
sont préchargées en dehors du chemin critique pour garantir < 300 ms.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config.database import get_database
from app.config.vector_db import (
    get_shared_chroma_client,
    get_cv_collection,
    CV_COLLECTION_NAME,
)

logger = logging.getLogger("smartrecrut-ai-agent")

from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection as ChromaCollection

# ---------------------------------------------------------------------------
# Cache global (préchargé au démarrage du worker via prewarm)
# ---------------------------------------------------------------------------
# IMPORTANT — Un SEUL client ChromaDB par processus :
#   build_chroma_client() ne doit PAS être appelé ici. Le worker et les autres
#   modules partagent le singleton défini dans app/config/vector_db.py.
#   Créer un second PersistentClient sur le même répertoire verrouille le
#   SQLite sous-jacent (chroma.sqlite3) et provoque les "déconnexions"
#   ChromaDB intermittentes observées.
_EMBEDDING_MODEL: Optional[SentenceTransformer] = None
_CHROMA_CLIENT: Optional[ClientAPI] = None
_CHROMA_COLLECTION: Optional[ChromaCollection] = None


def preload_embeddings_model() -> SentenceTransformer:
    """
    Précharge le modèle sentence-transformers dans le cache global.

    Appelée depuis le prewarm() du worker LiveKit pour éviter la latence
    au premier appel de build_candidate_context().
    """
    global _EMBEDDING_MODEL
    if _EMBEDDING_MODEL is None:
        logger.info("Preloading sentence-transformers model: all-MiniLM-L6-v2")
        _EMBEDDING_MODEL = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _EMBEDDING_MODEL


def preload_chroma() -> tuple[ClientAPI, ChromaCollection]:
    """
    Précharge le client et la collection ChromaDB dans le cache global.

    Appelée depuis le prewarm() du worker LiveKit.
    Retourne (client, collection).

    NB : réutilise le singleton du processus (get_shared_chroma_client) au
    lieu de créer un nouveau PersistentClient.
    """
    global _CHROMA_CLIENT, _CHROMA_COLLECTION
    if _CHROMA_CLIENT is None:
        logger.info("Preloading ChromaDB client and collection...")
        _CHROMA_CLIENT = get_shared_chroma_client()
        _CHROMA_COLLECTION = get_cv_collection(
            client=_CHROMA_CLIENT,
            collection_name=CV_COLLECTION_NAME,
        )
    # Type narrowing: both are guaranteed non-None after the block above
    assert _CHROMA_CLIENT is not None
    assert _CHROMA_COLLECTION is not None
    return _CHROMA_CLIENT, _CHROMA_COLLECTION


def preload_mongodb() -> None:
    """
    Force l'initialisation de la connexion MongoDB via Motor.

    Appelée depuis le prewarm() du worker LiveKit pour que la première
    requête MongoDB ne subisse pas la latence de connexion.
    """
    logger.info("Preloading MongoDB connection...")
    get_database()


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CandidateDynamicContext:
    """
    Contexte dynamique complet d'un candidat, prêt à être injecté
    dans le prompt système de l'agent recruteur.
    """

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
        if self.score_cosinus >= 0.85:
            return "Excellent"
        elif self.score_cosinus >= 0.70:
            return "Très bon"
        elif self.score_cosinus >= 0.50:
            return "Bon"
        elif self.score_cosinus >= 0.30:
            return "Moyen"
        else:
            return "Faible"


# ---------------------------------------------------------------------------
# Fonction principale
# ---------------------------------------------------------------------------

async def build_candidate_context(
    candidat_id: str,
    job_description: str,
) -> CandidateDynamicContext:
    """
    Construit le contexte dynamique enrichi pour un candidat donné.

    Étapes :
    1. Récupère les données du candidat dans MongoDB (nom, compétences, etc.)
    2. Vectorise la fiche de poste et interroge ChromaDB pour le score
       de matching et les extraits pertinents du CV.
    3. Génère un system_prompt_enrichi pour le LLM incluant :
       - le rôle de l'agent (Professeur Penpen)
       - le nom du candidat
       - le niveau d'adéquation avec la fiche de poste
       - les points clés à vérifier

    Performance : < 300 ms grâce au préchargement des connexions et modèles.
    """
    t0 = time.perf_counter()

    # ------------------------------------------------------------------
    # 1) Récupération MongoDB (parallélisable avec ChromaDB)
    # ------------------------------------------------------------------
    db = get_database()
    from bson import ObjectId

    # On essaie d'abord par _id (ObjectId), puis par uuid
    candidat_doc = None
    try:
        # Tentative de recherche par ObjectId
        if ObjectId.is_valid(candidat_id):
            candidat_doc = await db.candidats.find_one({"_id": ObjectId(candidat_id)})
    except Exception:
        pass

    if candidat_doc is None:
        # Fallback : recherche par champ uuid
        candidat_doc = await db.candidats.find_one({"uuid": candidat_id})

    if candidat_doc is None:
        # Dernier fallback : recherche par email (si le candidat_id ressemble à un email)
        candidat_doc = await db.candidats.find_one({"email": candidat_id})

    # ------------------------------------------------------------------
    # 2) Extraction des données candidat
    # ------------------------------------------------------------------
    nom = "Candidat"
    email = candidat_id
    competences: list[str] = []

    if candidat_doc:
        nom = candidat_doc.get("nom") or nom
        email = candidat_doc.get("email") or email
        competences = candidat_doc.get("competences") or []

        # Récupère l'uuid pour la recherche ChromaDB
        candidate_uuid = candidat_doc.get("uuid", str(candidat_doc.get("_id", "")))
    else:
        candidate_uuid = candidat_id

    # ------------------------------------------------------------------
    # 3) Interrogation ChromaDB : score de matching + extraits CV
    # ------------------------------------------------------------------
    collection = _CHROMA_COLLECTION
    if collection is None:
        # Fallback si le prewarm n'a pas été exécuté
        _, collection = preload_chroma()

    model = _EMBEDDING_MODEL
    if model is None:
        model = preload_embeddings_model()

    score_cosinus = 0.0
    cv_text_extrait = ""
    extraits_pertinents = ""

    try:
        # Vectorise la fiche de poste
        jd_embedding = model.encode(
            [job_description],
            normalize_embeddings=False,
            convert_to_numpy=True,
        )[0]
        jd_embedding = np.asarray(jd_embedding, dtype=np.float32).reshape(-1)

        # Cherche les CV les plus proches (top 5)
        results = collection.query(
            query_embeddings=[jd_embedding.tolist()],
            n_results=min(5, collection.count()),
            include=["metadatas", "documents", "embeddings", "distances"],
        )

        ids_list = (results.get("ids") or [[]])[0]
        metadatas_list = (results.get("metadatas") or [[]])[0]
        documents_list = (results.get("documents") or [[]])[0]
        embeddings_list = (results.get("embeddings") or [[]])[0]

        # Cherche le candidat cible parmi les résultats
        target_found = False
        for i, chroma_id in enumerate(ids_list):
            is_target = (
                chroma_id == candidate_uuid
                or chroma_id == str(candidat_doc.get("_id", "")) if candidat_doc else False
            )

            # Calcule le score cosinus
            cv_emb = embeddings_list[i] if i < len(embeddings_list) else None
            cv_vec = None
            if isinstance(cv_emb, list):
                cv_vec = np.asarray(cv_emb, dtype=np.float32).reshape(-1)
                dot = float(np.dot(jd_embedding, cv_vec))
                norm_a = float(np.linalg.norm(jd_embedding))
                norm_b = float(np.linalg.norm(cv_vec))
                if norm_a > 0 and norm_b > 0:
                    score = dot / (norm_a * norm_b)
                else:
                    score = 0.0
            else:
                score = 0.0

            if is_target:
                target_found = True
                score_cosinus = score
                # Récupère le texte du CV
                if i < len(documents_list):
                    cv_text_extrait = documents_list[i] or ""

            # Construit les extraits pertinents (top 3 avec extraits)
            if i < 3 and i < len(documents_list):
                doc_text = documents_list[i] or ""
                if doc_text:
                    # Extrait un snippet représentatif (200 premiers caractères)
                    snippet = doc_text[:200].replace("\n", " ").strip()
                    extraits_pertinents += f"\n  • CV #{i+1} (score: {score:.2f}): {snippet}..."

    except Exception as e:
        logger.error("ChromaDB query failed in build_candidate_context: %s", str(e))

    # ------------------------------------------------------------------
    # 4) Génération du prompt système enrichi
    # ------------------------------------------------------------------
    niveau = ""
    if score_cosinus >= 0.85:
        niveau = "Excellent"
    elif score_cosinus >= 0.70:
        niveau = "Très bon"
    elif score_cosinus >= 0.50:
        niveau = "Bon"
    elif score_cosinus >= 0.30:
        niveau = "Moyen"
    else:
        niveau = "Faible"

    # Points clés à vérifier (basés sur les compétences)
    points_cles = ""
    if competences:
        competences_cles = competences[:5]  # Top 5 compétences
        points_cles = (
            "Points clés à vérifier pendant l'entretien :\n"
            + "\n".join(f"  • Valider ses compétences en {c}" for c in competences_cles)
        )
    elif job_description:
        # Fallback : on extrait des mots-clés de la fiche de poste
        # (approche simplifiée sans spaCy pour la performance)
        import re
        keywords = re.findall(r'\b[A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ0-9\+#\.]{2,}\b', job_description[:2000])
        stop_words = {"le", "la", "les", "des", "une", "est", "dans", "pour", "avec", "sur", "sont", "que", "qui"}
        filtered = [w for w in keywords if w.lower() not in stop_words][:5]
        if filtered:
            points_cles = (
                "Points clés à vérifier pendant l'entretien :\n"
                + "\n".join(f"  • Discuter de son expérience avec {w}" for w in filtered)
            )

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

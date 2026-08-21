"""
Pipeline autonome de sourcing et de matching sémantique.

À exécuter avant un entretien LiveKit :
1. Structure le CV (compétences, expérience, diplômes, nom, email).
2. Upsert l'embedding CV dans ChromaDB.
3. Matche la JD contre les embeddings ChromaDB.
4. Persiste la shortlist dans MongoDB.shortlists.

Sortie : la liste triée des candidats shortlistés (MatchedCandidateResult).
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from bson import ObjectId

from app.agents.matching_agent import (
    SHORTLIST_THRESHOLD,
    MatchedCV,
    build_matching_profile,
    match_job_description,
    upsert_cv_embedding,
)
from app.agents.sourcing_agent import StructuredCV, extract_structured_cv_from_text
from app.application.sourcing_matching.types import MatchedCandidateResult
from app.config.database import get_database

logger = logging.getLogger("smartrecrut-ai-agent")


# ---------------------------------------------------------------------------
# Helpers de conversion
# ---------------------------------------------------------------------------


def _stable_jd_key(jd_text: str) -> str:
    """
    Calcule une clé SHA-256 stable pour le texte d'une fiche de poste.

    Args:
        jd_text: Texte brut de la fiche de poste.

    Returns:
        L'empreinte hexadécimale SHA-256 du texte normalisé.
    """
    raw = (jd_text or "").strip().encode("utf-8", errors="replace")
    return hashlib.sha256(raw).hexdigest()


def _resolve_candidat_uuid(existing_doc: Optional[dict[str, Any]]) -> uuid.UUID:
    """
    Retourne l'UUID ChromaDB d'un candidat.

    Pour un candidat inconnu ou un document ancien sans champ ``uuid``, un
    nouvel UUID est généré. Pour un candidat existant, l'UUID stocké est
    rejoué afin de conserver la stabilité de l'embedding ChromaDB.

    Args:
        existing_doc: Document MongoDB existant, ou ``None`` si inconnu.

    Returns:
        L'UUID à utiliser comme identifiant ChromaDB.

    Raises:
        ValueError: si la valeur ``uuid`` stockée est invalide.
    """
    if existing_doc is None:
        return uuid.uuid4()
    existing_uuid = existing_doc.get("uuid")
    if existing_uuid:
        return uuid.UUID(existing_uuid)
    return uuid.uuid4()


def _candidat_base_fields(
    *,
    structured: StructuredCV,
    nom: str,
    email: str,
    cv_url: Optional[str],
    candidat_uuid: uuid.UUID,
) -> dict[str, Any]:
    """
    Construit les champs d'un candidat communs à l'insertion et à la mise à jour.

    Args:
        structured: CV structuré extrait par l'agent de sourcing.
        nom: Nom complet du candidat.
        email: Adresse email du candidat.
        cv_url: URL du CV d'origine (optionnelle).
        candidat_uuid: UUID utilisé comme identifiant ChromaDB.

    Returns:
        Dictionnaire de champs prêt à être intégré dans un document MongoDB.
    """
    return {
        "uuid": str(candidat_uuid),
        "nom": nom,
        "email": email,
        "telephone": structured.telephone,
        "cv_url": cv_url,
        "competences": structured.competences,
        "profil": structured.profil,
        "experience_years": structured.experience_years,
        "diplomes": structured.diplomes,
        "certifications": structured.certifications,
        "langues": structured.langues,
        "centres_interet": structured.centres_interet,
        "localisation": structured.localisation,
        "experiences": structured.experiences,
    }


def _build_profile_input(structured: StructuredCV) -> dict[str, Any]:
    """
    Convertit un CV structuré en dictionnaire d'entrée du profil de matching.

    Les expériences du ``StructuredCV`` sont des chaînes brutes ; elles sont
    converties en dictionnaires ``{"poste", "description", "entreprise"}``
    compatibles avec ``build_matching_profile``.

    Args:
        structured: CV structuré extrait par l'agent de sourcing.

    Returns:
        Dictionnaire attendu par ``build_matching_profile``.
    """
    experiences: list[dict[str, str]] = []
    for experience in getattr(structured, "experiences", []):
        if isinstance(experience, str):
            experiences.append(
                {"poste": experience, "description": "", "entreprise": ""}
            )
        elif isinstance(experience, dict):
            experiences.append(experience)

    return {
        "profil": structured.profil or "",
        "competences": structured.competences or [],
        "experiences": experiences,
        "diplomes": structured.diplomes or [],
        "certifications": structured.certifications or [],
    }


def _display_score(score: float) -> float:
    """
    Ramène un score de matching au plancher d'affichage de la shortlist.

    Un candidat shortlisté affiche au minimum ``SHORTLIST_THRESHOLD`` (60 %)
    et sa valeur réelle dès qu'elle dépasse ce seuil :

        score_affiché = max(SHORTLIST_THRESHOLD, score_réel)
    """
    return round(float(max(SHORTLIST_THRESHOLD, score)), 4)


def _build_shortlist_document(match: MatchedCV, jd_key: str) -> dict[str, Any]:
    """
    Construit le document MongoDB d'une entrée de shortlist.

    Args:
        match: Résultat de matching ChromaDB d'un candidat.
        jd_key: Clé SHA-256 de la fiche de poste.

    Returns:
        Document prêt pour la collection ``shortlists``.
    """
    return {
        "jd_key": jd_key,
        "candidat_id": match.candidat_id,
        "score_cosinus": _display_score(match.score_cosinus),
        "nom_candidat": match.nom,
        "email_candidat": match.email,
        "cv_url": match.cv_url,
        "created_at": datetime.now(timezone.utc),
    }


def _to_matched_results(matches: list[MatchedCV]) -> list[MatchedCandidateResult]:
    """
    Convertit les résultats de l'agent de matching en types applicatifs.

    Args:
        matches: Résultats bruts retournés par ``match_job_description``.

    Returns:
        Liste triée des candidats shortlistés sous forme applicative.
    """
    return [
        MatchedCandidateResult(
            candidat_id=match.candidat_id,
            nom=match.nom,
            email=match.email,
            cv_url=match.cv_url,
            score_cosinus=_display_score(match.score_cosinus),
        )
        for match in matches
    ]


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


async def run_sourcing_and_semantic_matching_pipeline(
    *,
    cv_text: str,
    jd_text: str,
    candidate_cv_url: Optional[str] = None,
    top_k: int = 5,
    room_name: Optional[str] = None,
) -> list[MatchedCandidateResult]:
    """
    Exécute le pipeline sourcing + matching sémantique.

    Étapes :
    1. Extraction structurée du CV via l'agent de sourcing.
    2. Upsert du candidat dans MongoDB (clé d'unicité : email).
    3. Upsert de l'embedding du profil dans ChromaDB.
    4. Matching de la fiche de poste contre les embeddings ChromaDB.
    5. Persistance de la shortlist dans MongoDB et retour trié.

    Args:
        cv_text: Texte brut du CV.
        jd_text: Texte de la fiche de poste.
        candidate_cv_url: URL du CV (optionnelle).
        top_k: Nombre de candidats à matcher.
        room_name: Nom de la room LiveKit, utilisé comme nom de repli.

    Returns:
        La liste triée des candidats shortlistés.

    Raises:
        ValueError: si ``cv_text`` ou ``jd_text`` est vide.
    """
    await asyncio.sleep(0)

    if not cv_text or not cv_text.strip():
        raise ValueError("cv_text is required")
    if not jd_text or not jd_text.strip():
        raise ValueError("jd_text is required")

    structured = await extract_structured_cv_from_text(cv_text=cv_text)

    nom = structured.nom or (room_name or "Candidat")
    email = structured.email or (f"unknown-{uuid.uuid4().hex[:10]}@local.invalid")
    competences = structured.competences
    jd_key = _stable_jd_key(jd_text)

    db = get_database()

    # Étape 1 — Upsert candidat dans MongoDB (par email). L'ObjectId est
    # généré par MongoDB ; un UUID séparé est stocké pour ChromaDB.
    candidat_oid: ObjectId
    try:
        existing = await db.candidats.find_one({"email": email})
        candidat_uuid = _resolve_candidat_uuid(existing)

        if existing is None:
            candidat_document = _candidat_base_fields(
                structured=structured,
                nom=nom,
                email=email,
                cv_url=candidate_cv_url,
                candidat_uuid=candidat_uuid,
            )
            candidat_document["created_at"] = datetime.now(timezone.utc)
            candidat_document["evaluations"] = []
            result = await db.candidats.insert_one(candidat_document)
            candidat_oid = result.inserted_id
            logger.info("Candidat créé dans MongoDB: %s (%s) _id=%s", nom, email, candidat_oid)
        else:
            candidat_oid = existing["_id"]
            await db.candidats.update_one(
                {"_id": candidat_oid},
                {
                    "$set": _candidat_base_fields(
                        structured=structured,
                        nom=nom,
                        email=email,
                        cv_url=candidate_cv_url,
                        candidat_uuid=candidat_uuid,
                    )
                },
            )
            logger.info("Candidat existant mis à jour: %s (%s) _id=%s", nom, email, candidat_oid)
    except Exception as error:
        logger.error("MongoDB candidate upsert failed: %s", error)
        raise

    # Étape 2 — Construction du profil d'embedding, puis upsert dans ChromaDB.
    matching_text = build_matching_profile(_build_profile_input(structured))

    try:
        await upsert_cv_embedding(
            cv_text=cv_text,
            matching_text=matching_text,
            nom=nom,
            email=email,
            cv_url=candidate_cv_url,
            candidat_id=candidat_uuid,
            competences=competences,
            client=None,
        )
    except Exception as error:
        logger.error("Chroma upsert CV failed: %s", error)
        raise

    # Étape 3 — Matching ChromaDB <-> JD, enrichi depuis MongoDB.
    matches = await match_job_description(jd_text=jd_text, top_k=top_k, client=None)

    # Étape 4 — Persistance de la shortlist dans MongoDB (clé JD stable).
    shortlist_docs = [_build_shortlist_document(match, jd_key) for match in matches]

    try:
        if shortlist_docs:
            await db.shortlists.delete_many({"jd_key": jd_key})
            await db.shortlists.insert_many(shortlist_docs)
            logger.info(
                "Shortlists MongoDB persistées: %d entrées pour jd_key=%s",
                len(shortlist_docs),
                jd_key[:16],
            )
    except Exception as error:
        logger.error("MongoDB shortlists persist failed: %s", error)
        raise

    # Étape 5 — Conversion du résultat en types applicatifs.
    return _to_matched_results(matches)

from __future__ import annotations

import asyncio
import hashlib
import logging
import uuid
from datetime import datetime, timezone
from typing import Optional

from bson import ObjectId

from app.application.sourcing_matching.types import MatchedCandidateResult
from app.agents.matching_agent import build_matching_profile, match_job_description, upsert_cv_embedding
from app.agents.sourcing_agent import extract_structured_cv_from_text
from app.config.database import get_database

logger = logging.getLogger("smartrecrut-ai-agent")


def _stable_jd_key(jd_text: str) -> str:
    raw = (jd_text or "").strip().encode("utf-8", errors="replace")
    return hashlib.sha256(raw).hexdigest()


async def run_sourcing_and_semantic_matching_pipeline(
    *,
    cv_text: str,
    jd_text: str,
    candidate_cv_url: Optional[str] = None,
    top_k: int = 5,
    room_name: Optional[str] = None,
) -> list[MatchedCandidateResult]:
    """
    Pipeline autonome (à exécuter avant LiveKit) :

    1) Structure CV (compétences, expérience, diplômes, nom, email)
    2) Upsert embedding CV dans ChromaDB
    3) Match JD vs embeddings ChromaDB => meilleurs CV
    4) Persiste dans MongoDB.shortlists (jd_key, candidat_id, score_cosinus, etc.)

    Retourne la liste triée des candidats shortlistés.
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

    # 1) Upsert candidat dans MongoDB (par email).
    #    MongoDB génère l'ObjectId automatiquement. On stocke un uuid séparé pour ChromaDB.
    candidat_uuid: uuid.UUID
    candidat_oid: ObjectId
    try:
        existing = await db.candidats.find_one({"email": email})
        if existing is None:
            candidat_uuid = uuid.uuid4()
            result = await db.candidats.insert_one({
                "uuid": str(candidat_uuid),
                "nom": nom,
                "email": email,
                "telephone": structured.telephone,
                "cv_url": candidate_cv_url,
                "competences": competences,
                "profil": structured.profil,
                "experience_years": structured.experience_years,
                "diplomes": structured.diplomes,
                "certifications": structured.certifications,
                "langues": structured.langues,
                "centres_interet": structured.centres_interet,
                "localisation": structured.localisation,
                "experiences": structured.experiences,
                "created_at": datetime.now(timezone.utc),
                "evaluations": [],
            })
            candidat_oid = result.inserted_id
            logger.info("Candidat créé dans MongoDB: %s (%s) _id=%s", nom, email, candidat_oid)
        else:
            candidat_oid = existing["_id"]
            candidate_uuid_str = existing.get("uuid")
            if candidate_uuid_str:
                candidat_uuid = uuid.UUID(candidate_uuid_str)
            else:
                # Retro-compatibilité : si pas de champ uuid, on en génère un et on met à jour
                candidat_uuid = uuid.uuid4()
            # Mise à jour complète de tous les champs extraits par Gemini
            update_fields = {
                "uuid": str(candidat_uuid),
                "nom": nom,
                "email": email,
                "telephone": structured.telephone,
                "competences": competences,
                "profil": structured.profil,
                "experience_years": structured.experience_years,
                "diplomes": structured.diplomes,
                "certifications": structured.certifications,
                "langues": structured.langues,
                "centres_interet": structured.centres_interet,
                "localisation": structured.localisation,
                "experiences": structured.experiences,
                "cv_url": candidate_cv_url,
            }
            await db.candidats.update_one(
                {"_id": candidat_oid},
                {"$set": update_fields},
            )
            logger.info("Candidat existant mis à jour: %s (%s) _id=%s", nom, email, candidat_oid)

    except Exception as e:
        logger.error("MongoDB candidate upsert failed: %s", str(e))
        raise

    # 2) Construire le matching_text (profil optimisé) et upsert dans ChromaDB
    # Note: les expériences du StructuredCV sont en list[str], on les convertit
    # au format dict attendu par build_matching_profile
    structured_experiences: list[str] = getattr(structured, "experiences", [])
    exp_list: list[dict[str, str]] = []
    for exp in structured_experiences:
        if isinstance(exp, str):
            exp_list.append({"poste": exp, "description": "", "entreprise": ""})
        elif isinstance(exp, dict):
            exp_list.append(exp)

    candidat_data_for_profile = {
        "profil": structured.profil or "",
        "competences": competences or [],
        "experiences": exp_list,
        "diplomes": structured.diplomes or [],
        "certifications": structured.certifications or [],
    }

    matching_text = build_matching_profile(candidat_data_for_profile)

    try:
        _ = await upsert_cv_embedding(
            cv_text=cv_text,
            matching_text=matching_text,
            nom=nom,
            email=email,
            cv_url=candidate_cv_url,
            candidat_id=candidat_uuid,
            competences=competences,
            client=None,
        )
    except Exception as e:
        logger.error("Chroma upsert CV failed: %s", str(e))
        raise

    # 3) Matching Chroma <- JD (appelle match_job_description, enrichi depuis MongoDB)
    matches = await match_job_description(jd_text=jd_text, top_k=top_k, client=None)

    # 4) Persist shortlists dans MongoDB
    shortlist_docs: list[dict] = []
    for m in matches:
        shortlist_docs.append({
            "jd_key": jd_key,
            "candidat_id": m.candidat_id,  # _id MongoDB du candidat (str)
            "score_cosinus": float(m.score_cosinus),
            "nom_candidat": m.nom,
            "email_candidat": m.email,
            "cv_url": m.cv_url,
            "created_at": datetime.now(timezone.utc),
        })

    try:
        if shortlist_docs:
            await db.shortlists.delete_many({"jd_key": jd_key})
            await db.shortlists.insert_many(shortlist_docs)
            logger.info("Shortlists MongoDB persistées: %d entrées pour jd_key=%s", len(shortlist_docs), jd_key[:16])
    except Exception as e:
        logger.error("MongoDB shortlists persist failed: %s", str(e))
        raise

    # Conversion du résultat en type applicatif
    return [
        MatchedCandidateResult(
            candidat_id=m.candidat_id,
            nom=m.nom,
            email=m.email,
            cv_url=m.cv_url,
            score_cosinus=m.score_cosinus,
        )
        for m in matches
    ]

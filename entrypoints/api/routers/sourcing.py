"""
Routeurs de sourcing CV et de matching sémantique (``entrypoints.api``).

Extraits de l'ancien ``entrypoints/api.py`` : endpoints POST
/sourcing/process-cv et POST /sourcing/match. Les comportements HTTP sont
strictement identiques à l'implémentation historique monolithique.
"""

from __future__ import annotations

import hashlib
import logging
import tempfile
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.config.database import get_db
from entrypoints.api.models import (
    MatchedCandidateItem,
    MatchRequest,
    MatchResponse,
    ProcessCVResponse,
)

logger = logging.getLogger("smartrecrut-ai-api")

router = APIRouter(tags=["sourcing"])


@router.post(
    "/sourcing/process-cv",
    response_model=ProcessCVResponse,
    summary="Upload and process a CV PDF",
    status_code=201,
)
async def process_cv(
    file: UploadFile = File(..., description="Fichier CV au format PDF"),
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """
    Reçoit un fichier PDF de CV, extrait le texte, structure les informations
    (nom, email, compétences), enregistre le candidat dans MongoDB et ajoute
    son embedding dans ChromaDB.
    """
    from app.agents.matching_agent import upsert_cv_embedding
    from app.agents.sourcing_agent import process_pdf_cv

    # Validation du type de fichier.
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Seuls les fichiers PDF sont acceptés")

    tmp_path: Optional[Path] = None

    # Sauvegarde temporaire du PDF uploadé.
    try:
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Fichier vide")

        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(content)
            tmp_path = Path(tmp.name)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur lors de la lecture du fichier: {str(e)}")

    try:
        # 1) Extraction texte + structuration.
        cv_text, structured = await process_pdf_cv(tmp_path)

        nom = structured.nom or "Candidat sans nom"
        email = structured.email or f"cv-{uuid.uuid4().hex[:10]}@inconnu.local"
        competences = structured.competences

        # 2) Upsert dans MongoDB.
        candidat_uuid = uuid.uuid4()
        existing = await db.candidats.find_one({"email": email})

        if existing is None:
            result = await db.candidats.insert_one({
                "uuid": str(candidat_uuid),
                "nom": nom,
                "email": email,
                "telephone": structured.telephone,
                "cv_url": file.filename,
                "competences": competences,
                "profil": structured.profil,
                "experience_years": structured.experience_years,
                "diplomes": structured.diplomes,
                "certifications": structured.certifications,
                "langues": structured.langues,
                "centres_interet": structured.centres_interet,
                "localisation": structured.localisation,
                "experiences": structured.experiences,
                "created_at": datetime.utcnow(),
                "evaluations": [],
            })
            candidat_oid = result.inserted_id
            logger.info("POST /sourcing/process-cv: nouveau candidat %s (%s)", nom, email)
        else:
            candidat_oid = existing["_id"]
            existing_uuid = existing.get("uuid")
            candidat_uuid = uuid.UUID(existing_uuid) if existing_uuid else uuid.uuid4()
            # Mise à jour de tous les champs extraits par Gemini.
            await db.candidats.update_one(
                {"_id": candidat_oid},
                {"$set": {
                    "cv_url": file.filename,
                    "nom": nom,
                    "email": email,
                    "telephone": structured.telephone,
                    "competences": competences,
                    "uuid": str(candidat_uuid),
                    "profil": structured.profil,
                    "experience_years": structured.experience_years,
                    "diplomes": structured.diplomes,
                    "certifications": structured.certifications,
                    "langues": structured.langues,
                    "centres_interet": structured.centres_interet,
                    "localisation": structured.localisation,
                    "experiences": structured.experiences,
                }},
            )
            logger.info("POST /sourcing/process-cv: candidat existant mis à jour %s (%s)", nom, email)

        # 3) Vectorisation et upsert dans ChromaDB.
        await upsert_cv_embedding(
            cv_text=cv_text,
            nom=nom,
            email=email,
            cv_url=file.filename,
            candidat_id=candidat_uuid,
            client=None,
        )

        return ProcessCVResponse(
            candidat_id=str(candidat_oid),
            nom=nom,
            email=email,
            competences=competences,
            message="CV traité avec succès et embedding ajouté à ChromaDB.",
        )

    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.exception("Erreur lors du traitement du CV")
        raise HTTPException(status_code=500, detail=f"Erreur interne: {str(e)}")
    finally:
        # Nettoyage du fichier temporaire.
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass


@router.post(
    "/sourcing/match",
    response_model=MatchResponse,
    summary="Match a job description against CV database",
)
async def match_job(
    body: MatchRequest,
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """
    Prend le texte d'une fiche de poste en entrée et retourne la shortlist
    des candidats les plus pertinents avec leurs scores de compatibilité.
    """
    from app.agents.matching_agent import match_job_description

    jd_text = body.jd_text
    top_k = body.top_k

    if not jd_text or not jd_text.strip():
        raise HTTPException(status_code=400, detail="jd_text is required")

    try:
        matches = await match_job_description(jd_text=jd_text, top_k=top_k, client=None)
    except Exception as e:
        logger.exception("Erreur lors du matching sémantique")
        raise HTTPException(status_code=500, detail=f"Erreur de matching: {str(e)}")

    # Persiste la shortlist dans MongoDB pour traçabilité.
    jd_key = hashlib.sha256(jd_text.strip().encode("utf-8")).hexdigest()
    shortlist_docs = [
        {
            "jd_key": jd_key,
            "candidat_id": m.candidat_id,
            "score_cosinus": m.score_cosinus,
            "nom_candidat": m.nom,
            "email_candidat": m.email,
            "cv_url": m.cv_url,
            "created_at": datetime.utcnow(),
        }
        for m in matches
    ]
    if shortlist_docs:
        try:
            await db.shortlists.delete_many({"jd_key": jd_key})
            await db.shortlists.insert_many(shortlist_docs)
        except Exception as e:
            logger.warning("Échec persistence shortlist: %s", str(e))

    return MatchResponse(
        jd_key=jd_key,
        matches=[
            MatchedCandidateItem(
                candidat_id=m.candidat_id,
                nom=m.nom,
                email=m.email,
                cv_url=m.cv_url,
                score_cosinus=m.score_cosinus,
            )
            for m in matches
        ],
    )


__all__ = ["router"]

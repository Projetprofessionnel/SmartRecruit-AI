"""
Point d'entrée de l'API REST pour la consultation des données (MongoDB via Motor)
et le pipeline de Sourcing & Matching sémantique.
"""

import logging
import asyncio
import tempfile
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, Depends, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.config.database import get_db, create_indexes, close_db
from app.models.schemas import (
    DecisionUpdateRequest,
    DecisionResponse,
    EvaluationRead,
    ReportRead,
)
from motor.motor_asyncio import AsyncIOMotorDatabase

logger = logging.getLogger("smartrecrut-ai-api")


# ---------------- Lifespan ----------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Gestion du cycle de vie de l'application :
    - Création des index MongoDB au démarrage.
    """
    max_retries = 5
    retry_delay = 3

    for i in range(max_retries):
        try:
            logger.info(f"Tentative de connexion MongoDB et création des index ({i+1}/{max_retries})...")
            await create_indexes()
            logger.info("MongoDB prêt et index vérifiés.")
            break
        except Exception as e:
            if i == max_retries - 1:
                logger.error(f"Échec critique après {max_retries} tentatives : {e}")
                raise
            logger.warning(f"MongoDB pas encore prêt : {e}. Nouvelle tentative dans {retry_delay}s...")
            await asyncio.sleep(retry_delay)

    yield
    await close_db()


app = FastAPI(
    title="SmartRecrut AI API",
    description="API for managing SmartRecrut AI candidates, evaluations, and semantic matching (MongoDB).",
    version="2.1.0",
    lifespan=lifespan,
)

# CORS — autorise le frontend React sur localhost:5173
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------- Helpers ----------------

def _serialize_candidat(doc: dict) -> dict:
    """Convertit un document MongoDB (avec _id ObjectId) en dict JSON-friendly."""
    if doc is None:
        return None
    doc["id"] = str(doc.pop("_id"))
    return doc


def _serialize_evaluation(eval_dict: dict) -> dict:
    """Normalise une évaluation pour l'API (garantit les champs optionnels)."""
    return {
        "id": eval_dict.get("id", ""),
        "score_pertinence": float(eval_dict.get("score_pertinence", 5.0)),
        "score_clarte": float(eval_dict.get("score_clarte", 5.0)),
        "score_coherence": float(eval_dict.get("score_coherence", 5.0)),
        "score_maitrise_technique": float(eval_dict.get("score_maitrise_technique", 5.0)),
        "score_soft_skills": float(eval_dict.get("score_soft_skills", 5.0)),
        "score_argumentation": float(eval_dict.get("score_argumentation", 5.0)),
        "commentaires_ia": eval_dict.get("commentaires_ia", ""),
        "forces": eval_dict.get("forces") or [],
        "faiblesses": eval_dict.get("faiblesses") or [],
        "synthese": eval_dict.get("synthese", ""),
        "decision": eval_dict.get("decision", "En attente"),
        "decision_date": eval_dict.get("decision_date"),
        "decision_commentaire": eval_dict.get("decision_commentaire"),
        "transcription_complete": eval_dict.get("transcription_complete", ""),
        "date_entretien": eval_dict.get("date_entretien", datetime.utcnow()),
    }


# ---------------- Modèles locaux (spécifiques API) ----------------
# Note : EvaluationRead et ReportRead sont importés depuis app.models.schemas

class CandidatRead(BaseModel):
    id: str
    nom: str
    email: str
    telephone: Optional[str] = None
    cv_url: Optional[str] = None
    competences: List[str] = []
    created_at: datetime
    evaluations: List[EvaluationRead] = []

    class Config:
        from_attributes = True


class ProcessCVResponse(BaseModel):
    """Réponse après traitement d'un CV PDF."""
    candidat_id: str
    nom: str
    email: str
    competences: List[str]
    message: str


class MatchRequest(BaseModel):
    """Requête pour le matching sémantique."""
    jd_text: str = Field(..., description="Texte de la fiche de poste")
    top_k: int = Field(default=5, ge=1, le=20, description="Nombre de CV à retourner")


class MatchedCandidateItem(BaseModel):
    """Un candidat matché dans la shortlist."""
    candidat_id: Optional[str]
    nom: Optional[str]
    email: Optional[str]
    cv_url: Optional[str]
    score_cosinus: float


class MatchResponse(BaseModel):
    """Réponse du matching sémantique."""
    jd_key: str
    matches: List[MatchedCandidateItem]


# ---------------- GET Endpoints (consultation) ----------------

@app.get("/candidats", response_model=List[CandidatRead], summary="List all candidates")
async def list_candidats(db: AsyncIOMotorDatabase = Depends(get_db)):
    """
    Récupère tous les candidats (limité à 100).
    """
    cursor = db.candidats.find().limit(100)
    candidats = []
    async for doc in cursor:
        candidats.append(_serialize_candidat(doc))
    return candidats


@app.get("/candidats/{candidat_id}", response_model=CandidatRead, summary="Get candidate by ID")
async def get_candidat(
    candidat_id: str,
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """
    Récupère un candidat par son ID (ObjectId 24-char hex).
    """
    from bson import ObjectId
    from bson.errors import InvalidId

    try:
        oid = ObjectId(candidat_id)
    except InvalidId:
        raise HTTPException(status_code=400, detail="Invalid candidate ID format")

    doc = await db.candidats.find_one({"_id": oid})
    if doc is None:
        raise HTTPException(status_code=404, detail="Candidat not found")
    return _serialize_candidat(doc)


@app.get(
    "/candidats/{candidat_id}/evaluations",
    response_model=List[EvaluationRead],
    summary="List evaluations for a specific candidate",
)
async def list_candidat_evaluations(
    candidat_id: str,
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """
    Toutes les évaluations d'un candidat précis.
    """
    from bson import ObjectId
    from bson.errors import InvalidId

    try:
        oid = ObjectId(candidat_id)
    except InvalidId:
        raise HTTPException(status_code=400, detail="Invalid candidate ID format")

    doc = await db.candidats.find_one({"_id": oid})
    if doc is None:
        raise HTTPException(status_code=404, detail="Candidat not found")

    evaluations = doc.get("evaluations", [])
    return [_serialize_evaluation(e) for e in evaluations]


# ---------------- Report Endpoints (RH) ----------------

@app.get(
    "/reports/candidat/{candidat_id}",
    response_model=ReportRead,
    summary="Get complete report for a candidate (profile + all evaluations with scores)",
)
async def get_candidat_report(
    candidat_id: str,
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """
    Récupère le rapport RH complet d'un candidat :
    - Profil (nom, email, compétences)
    - Toutes les évaluations avec les 6 scores NLP/ML + décision RH

    Accepte un ObjectId MongoDB (24 caractères hex) ou un email.
    """
    from bson import ObjectId
    from bson.errors import InvalidId

    # Cherche le candidat par ObjectId ou par email
    doc = None
    try:
        oid = ObjectId(candidat_id)
        doc = await db.candidats.find_one({"_id": oid})
    except InvalidId:
        # Ce n'est pas un ObjectId → on tente par email
        doc = await db.candidats.find_one({"email": candidat_id})

    if doc is None:
        raise HTTPException(status_code=404, detail="Candidat not found")

    evaluations_raw = doc.get("evaluations", [])
    evaluations_serialized = [_serialize_evaluation(e) for e in evaluations_raw]

    return ReportRead(
        candidat_id=str(doc["_id"]),
        nom=doc.get("nom", "Inconnu"),
        email=doc.get("email", ""),
        competences=doc.get("competences", []),
        evaluations=[
            EvaluationRead(**ev) for ev in evaluations_serialized
        ],
    )


@app.post(
    "/reports/{evaluation_id}/decision",
    response_model=DecisionResponse,
    summary="Record the final HR decision on an evaluation (Validé / Rejeté)",
)
async def set_evaluation_decision(
    evaluation_id: str,
    body: DecisionUpdateRequest,
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """
    Permet au manager RH d'enregistrer une décision finale sur une évaluation.

    La décision est stockée directement dans le sous-document `evaluations`
    du candidat (MongoDB).

    Décisions acceptées : Validé, Rejeté, En attente.
    """
    now = datetime.utcnow()

    # Met à jour le sous-document évaluation identifié par evaluation_id
    # dans le tableau `evaluations` du document candidat
    result = await db.candidats.update_one(
        {"evaluations.id": evaluation_id},
        {
            "$set": {
                "evaluations.$.decision": body.decision,
                "evaluations.$.decision_date": now,
                "evaluations.$.decision_commentaire": body.commentaire,
            }
        },
    )

    if result.matched_count == 0:
        raise HTTPException(
            status_code=404,
            detail=f"Évaluation avec id={evaluation_id} non trouvée.",
        )

    logger.info(
        "Décision RH enregistrée : evaluation_id=%s decision=%s",
        evaluation_id,
        body.decision,
    )

    return DecisionResponse(
        message="Décision enregistrée avec succès.",
        evaluation_id=evaluation_id,
        decision=body.decision,
        decision_date=now,
    )


# ---------------- POST Endpoints (sourcing & matching) ----------------

@app.post(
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
    (nom, email, compétences), enregistre le candidat dans MongoDB et
    ajoute son embedding dans ChromaDB.

    Retourne les informations du candidat créé ou mis à jour.
    """
    from app.agents.sourcing_agent import process_pdf_cv
    from app.agents.matching_agent import upsert_cv_embedding

    # Validation du type de fichier
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Seuls les fichiers PDF sont acceptés")

    tmp_path: Optional[Path] = None

    # Sauvegarde temporaire du PDF uploadé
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
        # 1) Extraction texte + structuration
        cv_text, structured = await process_pdf_cv(tmp_path)

        nom = structured.nom or "Candidat sans nom"
        email = structured.email or f"cv-{uuid.uuid4().hex[:10]}@inconnu.local"
        competences = structured.competences

        # 2) Upsert dans MongoDB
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
            # Mise à jour de tous les champs extraits par Gemini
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

        # 3) Vectorisation et upsert dans ChromaDB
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
        # Nettoyage du fichier temporaire
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass


@app.post(
    "/sourcing/match",
    response_model=MatchResponse,
    summary="Match a job description against CV database",
)
async def match_job(
    body: MatchRequest,
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """
    Prend le texte d'une fiche de poste en entrée et retourne
    la shortlist des candidats les plus pertinents avec leurs scores de compatibilité.
    """
    from app.agents.matching_agent import match_job_description
    import hashlib

    jd_text = body.jd_text
    top_k = body.top_k

    if not jd_text or not jd_text.strip():
        raise HTTPException(status_code=400, detail="jd_text is required")

    try:
        matches = await match_job_description(jd_text=jd_text, top_k=top_k, client=None)
    except Exception as e:
        logger.exception("Erreur lors du matching sémantique")
        raise HTTPException(status_code=500, detail=f"Erreur de matching: {str(e)}")

    # Persiste la shortlist dans MongoDB pour traçabilité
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

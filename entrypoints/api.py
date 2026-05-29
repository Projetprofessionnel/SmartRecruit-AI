"""
Point d'entrée de l'API REST pour la consultation des données.
"""

import logging
from contextlib import asynccontextmanager
import socket
from fastapi import FastAPI, Depends, HTTPException
import asyncio
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from sqlalchemy.orm import selectinload
from pydantic import BaseModel, Field
from datetime import datetime
from typing import List, Optional
import uuid

from app.infrastructure.database.session import get_session, engine
from app.infrastructure.database.models.base import Base
from app.infrastructure.database.models.candidat import Candidat # Corrected import
from app.infrastructure.database.models.evaluation import Evaluation # Corrected import
 
logger = logging.getLogger("ai-recruiter-api")

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Gestion du cycle de vie de l'application :
    - Tentative de connexion et création des tables au démarrage.
    """
    max_retries = 5
    retry_delay = 3
    
    for i in range(max_retries):
        try:
            logger.info(f"Tentative de connexion à la base de données ({i+1}/{max_retries})...")
            async with engine.begin() as conn:
                # run_sync est nécessaire pour create_all avec SQLAlchemy async
                await conn.run_sync(Base.metadata.create_all)
            logger.info("Base de données prête et tables vérifiées.")
            break
        except (socket.gaierror, Exception) as e:
            if i == max_retries - 1:
                logger.error(f"Échec critique après {max_retries} tentatives : {e}")
                raise
            logger.warning(f"La base de données n'est pas encore prête : {e}. Nouvelle tentative dans {retry_delay}s...")
            await asyncio.sleep(retry_delay)

    yield
    # Shutdown logic if needed
    await engine.dispose()

# Setup de l'app avec la doc interactive activée
app = FastAPI(
    title="AI Recruiter API",
    description="API for managing AI Recruiter candidates and evaluations.",
    version="1.0.0",
    lifespan=lifespan,
)

# --- Pydantic Models for API Response ---

class CandidatBase(BaseModel):
    nom: str
    email: str
    telephone: Optional[str] = None
    cv_url: Optional[str] = None

# Schema de sortie pour les candidats
class CandidatRead(CandidatBase):
    id: uuid.UUID
    created_at: datetime

    class Config:
        from_attributes = True

class EvaluationBase(BaseModel):
    score_pertinence: float = Field(..., ge=0.0, le=10.0)
    score_clarte: float = Field(..., ge=0.0, le=10.0)
    score_coherence: float = Field(..., ge=0.0, le=10.0)
    transcription_complete: str
    commentaires_ia: str

# Schema pour la liste des évaluations
class EvaluationRead(EvaluationBase):
    id: uuid.UUID
    candidat_id: uuid.UUID
    date_entretien: datetime

    class Config:
        from_attributes = True

# Schema détaillé : inclut les infos du candidat via la relation SQLAlchemy
class EvaluationDetail(EvaluationRead):
    candidat: CandidatRead

    class Config:
        from_attributes = True

# --- API Endpoints ---

@app.get("/candidats", response_model=List[CandidatRead], summary="List all candidates")
async def list_candidats(
    session: AsyncSession = Depends(get_session)
):
    """
    Récupère tout le monde en base. Pratique pour avoir une vue globale.
    """
    result = await session.execute(select(Candidat))
    candidats = result.scalars().all()
    return list(candidats)

@app.get("/candidats/{candidat_id}/evaluations", response_model=List[EvaluationRead], summary="List evaluations for a specific candidate")
async def list_candidat_evaluations(
    candidat_id: uuid.UUID,
    session: AsyncSession = Depends(get_session)
):
    """
    Toutes les sessions d'un candidat précis. 
    Si l'ID n'existe pas, on renvoie une 404 direct.
    """
    # Vérif d'existence
    candidat_result = await session.execute(
        select(Candidat).where(Candidat.id == candidat_id)
    )
    candidat = candidat_result.scalar_one_or_none()
    if not candidat:
        raise HTTPException(status_code=404, detail="Candidat not found")

    # Fetch des évaluations liées
    result = await session.execute(
        select(Evaluation).where(Evaluation.candidat_id == candidat_id)
    )
    evaluations = result.scalars().all()
    return list(evaluations)

@app.get("/evaluations/{evaluation_id}", response_model=EvaluationDetail, summary="Get details of a specific evaluation")
async def get_evaluation_detail(
    evaluation_id: uuid.UUID,
    session: AsyncSession = Depends(get_session)
):
    """
    Détail d'un entretien. On utilise selectinload pour ramener 
    les infos du candidat en une seule requête (plus perf).
    """
    result = await session.execute(
        select(Evaluation)
        # Chargement de la relation définie dans le modèle
        .options(selectinload(Evaluation.candidat))
        .where(Evaluation.id == evaluation_id)
    )
    evaluation = result.scalar_one_or_none()
    if not evaluation:
        raise HTTPException(status_code=404, detail="Evaluation not found")

    return evaluation
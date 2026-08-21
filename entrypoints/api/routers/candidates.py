"""
Routeurs de consultation candidats (``entrypoints.api``).

Extraits de l'ancien ``entrypoints/api.py`` : endpoints GET /candidats,
GET /candidats/{candidat_id} et GET /candidats/{candidat_id}/evaluations.
Les comportements HTTP sont strictement identiques à l'implémentation
historique monolithique.
"""

from __future__ import annotations

import logging
from typing import List

from fastapi import APIRouter, Depends, HTTPException
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.config.database import get_db
from app.models.schemas import EvaluationRead
from entrypoints.api.models import CandidatRead
from entrypoints.api.serializers import serialize_candidat, serialize_evaluation

logger = logging.getLogger("smartrecrut-ai-api")

router = APIRouter(tags=["candidats"])


@router.get("/candidats", response_model=List[CandidatRead], summary="List all candidates")
async def list_candidats(db: AsyncIOMotorDatabase = Depends(get_db)):
    """Récupère tous les candidats (limité à 100)."""
    cursor = db.candidats.find().limit(100)
    candidats = []
    async for doc in cursor:
        candidats.append(serialize_candidat(doc))
    return candidats


@router.get("/candidats/{candidat_id}", response_model=CandidatRead, summary="Get candidate by ID")
async def get_candidat(
    candidat_id: str,
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """Récupère un candidat par son ID (ObjectId 24-char hex)."""
    from bson import ObjectId
    from bson.errors import InvalidId

    try:
        oid = ObjectId(candidat_id)
    except InvalidId:
        raise HTTPException(status_code=400, detail="Invalid candidate ID format")

    doc = await db.candidats.find_one({"_id": oid})
    if doc is None:
        raise HTTPException(status_code=404, detail="Candidat not found")
    return serialize_candidat(doc)


@router.get(
    "/candidats/{candidat_id}/evaluations",
    response_model=List[EvaluationRead],
    summary="List evaluations for a specific candidate",
)
async def list_candidat_evaluations(
    candidat_id: str,
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """Toutes les évaluations d'un candidat précis."""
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
    return [serialize_evaluation(e) for e in evaluations]


__all__ = ["router"]

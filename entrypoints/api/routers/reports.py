"""
Routeurs de rapports RH (``entrypoints.api``).

Extraits de l'ancien ``entrypoints/api.py`` : endpoints GET
/reports/candidat/{candidat_id} et POST /reports/{evaluation_id}/decision.
Les comportements HTTP sont strictement identiques à l'implémentation
historique monolithique.
"""

from __future__ import annotations

import logging
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.config.database import get_db
from app.models.schemas import (
    DecisionResponse,
    DecisionUpdateRequest,
    EvaluationRead,
    ReportRead,
)
from entrypoints.api.serializers import serialize_evaluation

logger = logging.getLogger("smartrecrut-ai-api")

router = APIRouter(tags=["reports"])


@router.get(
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
    - Toutes les évaluations avec les 6 scores + décision RH

    Accepte un ObjectId MongoDB (24 caractères hex) ou un email.
    """
    from bson import ObjectId
    from bson.errors import InvalidId

    # Cherche le candidat par ObjectId ou par email.
    doc = None
    try:
        oid = ObjectId(candidat_id)
        doc = await db.candidats.find_one({"_id": oid})
    except InvalidId:
        doc = await db.candidats.find_one({"email": candidat_id})

    if doc is None:
        raise HTTPException(status_code=404, detail="Candidat not found")

    evaluations_raw = doc.get("evaluations", [])
    evaluations_serialized = [serialize_evaluation(e) for e in evaluations_raw]

    return ReportRead(
        candidat_id=str(doc["_id"]),
        nom=doc.get("nom", "Inconnu"),
        email=doc.get("email", ""),
        competences=doc.get("competences", []),
        evaluations=[EvaluationRead(**ev) for ev in evaluations_serialized],
    )


@router.post(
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

    La décision est stockée directement dans le sous-document ``evaluations``
    du candidat (MongoDB).
    """
    now = datetime.utcnow()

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


__all__ = ["router"]

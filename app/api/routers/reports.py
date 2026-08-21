"""
Routeurs REST des rapports d'évaluation (JSON et PDF).

Extrait de ``app/api/main.py`` : la génération du payload du rapport RH et
les endpoints de téléchargement sont isolés pour être testables sans
le monolithe d'origine.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse, Response

logger = logging.getLogger("smartrecrut-api")

router = APIRouter(tags=["reports"])


# ---------------------------------------------------------------------------
# Helpers de construction du rapport RH
# ---------------------------------------------------------------------------

def _build_evaluations_detail_from_transcript(
    evaluation: dict[str, Any],
    nom_candidat: str = "",
) -> list[dict[str, Any]]:
    """
    Reconstruit le détail par question d'un rapport ANCIEN (rétrocompatibilité).

    Les anciens rapports (sans ``evaluations_detail``) ne stockent que les
    moyennes globales et la transcription brute : on reconstruit un détail
    minimal question par question pour que le recruteur dispose toujours des
    justificatifs des scores.

    Args:
        evaluation: Le sous-document évaluation MongoDB.
        nom_candidat: Nom du candidat (pour identifier le locuteur).

    Returns:
        Liste de dicts {"question", "reponse", "scores", "commentaire"}.
    """
    if not evaluation:
        return []

    transcript = evaluation.get("transcription_complete") or ""
    if not transcript or not transcript.strip():
        return []

    try:
        from app.services.eval_rag_service import extract_qa_pairs

        pairs = extract_qa_pairs(transcript)
    except Exception:
        pairs = []

    if not pairs:
        return []

    detail: list[dict[str, Any]] = []
    for pair in pairs:
        detail.append({
            "question": pair.get("question", ""),
            "reponse": pair.get("reponse", ""),
            "scores": {
                "score_pertinence": evaluation.get("score_pertinence", 0.0),
                "score_clarte": evaluation.get("score_clarte", 0.0),
                "score_coherence": evaluation.get("score_coherence", 0.0),
                "score_maitrise_technique": evaluation.get("score_maitrise_technique", 0.0),
                "score_soft_skills": evaluation.get("score_soft_skills", 0.0),
                "score_argumentation": evaluation.get("score_argumentation", 0.0),
            },
            "commentaire": (
                "Scores globaux du rapport (ancien format) : le détail par "
                "question n'était pas enregistré à la génération de ce rapport."
            ),
            "forces": evaluation.get("forces", []),
            "faiblesses": evaluation.get("faiblesses", []),
        })

    return detail


def _build_report_payload(doc: dict[str, Any]) -> dict[str, Any]:
    """
    Construit le payload complet du rapport RH d'un candidat.

    Extrait la dernière évaluation du tableau ``evaluations``, reconstruit le
    détail question par question si l'évaluation est ancienne, et masque les
    identifiants techniques rattachés aux candidats fantômes.
    """
    evaluations = doc.get("evaluations", []) or []
    last_evaluation = evaluations[-1] if evaluations else {}

    decision_justification = last_evaluation.get("decision_justification", "")

    # Justificatifs de chaque score par question (rétrocompatibilité).
    evaluations_detail = last_evaluation.get("evaluations_detail", [])
    if not evaluations_detail:
        evaluations_detail = _build_evaluations_detail_from_transcript(
            last_evaluation,
            doc.get("nom", "Inconnu"),
        )

    # Masquage des identifiants techniques (candidats fantômes) : on n'affiche
    # jamais les valeurs hex (nom/email) créées à la volée lors d'exécutions
    # antérieures.
    raw_nom = doc.get("nom", "Inconnu") or "Inconnu"
    raw_email = doc.get("email", "") or ""
    is_hex_nom = bool(re.fullmatch(r"[0-9a-fA-F]{6,}", raw_nom))
    is_hex_email = bool(re.fullmatch(r"[0-9a-fA-F]{6,}", raw_email))

    return {
        "candidat_id": str(doc["_id"]),
        "nom": "Candidat inconnu" if is_hex_nom else raw_nom,
        "email": "" if is_hex_email else raw_email,
        "competences": doc.get("competences") or [],
        "decision_status": doc.get("decision_status", "N/A"),
        "matching_score": doc.get("matching_score", 0.0),
        "livekit_room": doc.get("livekit_room"),
        "evaluation": {
            "score_pertinence": last_evaluation.get("score_pertinence", 0.0),
            "score_clarte": last_evaluation.get("score_clarte", 0.0),
            "score_coherence": last_evaluation.get("score_coherence", 0.0),
            "score_maitrise_technique": last_evaluation.get("score_maitrise_technique", 0.0),
            "score_soft_skills": last_evaluation.get("score_soft_skills", 0.0),
            "score_argumentation": last_evaluation.get("score_argumentation", 0.0),
            "moyenne_generale": last_evaluation.get("moyenne_generale", 0.0),
            "forces": last_evaluation.get("forces", []),
            "faiblesses": last_evaluation.get("faiblesses", []),
            "synthese": last_evaluation.get("synthese", ""),
            # Décision : recommandation du LLM normalisée, jamais "En attente"
            # une fois l'évaluation terminée (fallback déterministe sur scores).
            "decision": last_evaluation.get("decision", "En attente"),
            "decision_justification": decision_justification or (
                "Aucun justificatif disponible pour cette décision."
            ),
            "evaluations_detail": evaluations_detail,
            "date_entretien": str(last_evaluation.get("date_entretien", "")),
        },
        "generated_at": datetime.utcnow().isoformat(),
    }


# ---------------------------------------------------------------------------
# GET /reports/download/{candidat_id}
# ---------------------------------------------------------------------------

@router.get("/reports/download/{candidat_id}")
async def download_report(candidat_id: str):
    """Télécharge le rapport RH JSON d'un candidat."""
    from bson import ObjectId

    from app.config.database import get_database

    db = get_database()

    doc = None
    try:
        if ObjectId.is_valid(candidat_id):
            doc = await db.candidats.find_one({"_id": ObjectId(candidat_id)})
    except Exception:
        pass

    if doc is None:
        doc = await db.candidats.find_one({"email": candidat_id})
    if doc is None:
        doc = await db.candidats.find_one({"uuid": candidat_id})
    if doc is None:
        raise HTTPException(status_code=404, detail="Candidat non trouvé.")

    report = _build_report_payload(doc)

    return JSONResponse(
        content=report,
        media_type="application/json",
        headers={
            "Content-Disposition": f'attachment; filename="rapport_{candidat_id[:12]}.json"',
        },
    )


# ---------------------------------------------------------------------------
# GET /candidats/{candidat_id}/pdf-report — rapport PDF téléchargeable
# ---------------------------------------------------------------------------

@router.get("/candidats/{candidat_id}/pdf-report")
async def download_pdf_report(candidat_id: str):
    """
    Génère à la volée le rapport PDF d'évaluation d'un candidat.

    Erreurs :
      404 — candidat introuvable
      400 — aucune évaluation disponible
      500 — échec de génération du PDF
    """
    from app.agents.evaluation_agent import resolve_candidat_doc

    doc = await resolve_candidat_doc(candidat_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Candidat introuvable")

    if not (doc.get("evaluations") or []):
        raise HTTPException(
            status_code=400,
            detail="L'évaluation n'est pas encore complétée",
        )

    try:
        report_json = _build_report_payload(doc)
        from app.utils.pdf_generator import generate_candidate_pdf_report

        pdf_bytes = generate_candidate_pdf_report(report_json)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Échec génération PDF pour %s", candidat_id)
        raise HTTPException(status_code=500, detail=f"Impossible de générer le PDF : {str(e)}")

    filename = f"Rapport_Evaluation_{report_json.get('nom', 'Candidat')}.pdf".replace(" ", "_")

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )

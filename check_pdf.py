"""Script de vérification : génère un PDF de rapport via l'API interne."""
import asyncio
import json
import sys

from app.api.routers.reports import _build_report_payload
from app.config.database import get_database


async def main() -> None:
    db = get_database()
    candidate = await db.candidats.find_one({"evaluations.0": {"$exists": True}})
    if candidate is None:
        # Aucune évaluation en base : on génère un rapport factice pour
        # prouver que reportlab fonctionne dans l'environnement.
        report = {
            "candidat_id": "000000000000000000000000",
            "nom": "Candidat test",
            "email": "test@example.com",
            "competences": ["python", "sql"],
            "decision_status": "VALIDATED",
            "matching_score": 0.85,
            "livekit_room": None,
            "evaluation": {
                "score_pertinence": 0.8,
                "score_clarte": 0.75,
                "score_coherence": 0.82,
                "score_maitrise_technique": 0.78,
                "score_soft_skills": 0.7,
                "score_argumentation": 0.76,
                "moyenne_generale": 0.77,
                "forces": ["Rigueur", "Technique"],
                "faiblesses": ["Communication"],
                "synthese": "Bon profil, à confirmer en entretien.",
                "decision": "Validé",
                "decision_justification": "Score global élevé.",
                "evaluations_detail": [
                    {
                        "question": "Présentez-vous",
                        "reponse": "Je suis data scientist...",
                        "scores": {"score_pertinence": 0.8},
                        "commentaire": "Réponse structurée.",
                        "forces": ["Clarté"],
                        "faiblesses": [],
                    }
                ],
                "date_entretien": "2026-08-20 10:00:00",
            },
            "generated_at": "2026-08-20T22:00:00.000Z",
        }
    else:
        report = _build_report_payload(candidate)

    from app.utils.pdf_generator import generate_candidate_pdf_report

    pdf_bytes = generate_candidate_pdf_report(report)
    print("PDF_OK", len(pdf_bytes), "bytes", "matching_score:", report["matching_score"])
    sys.exit(0)


if __name__ == "__main__":
    asyncio.run(main())

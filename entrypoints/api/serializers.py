"""
Sérialiseurs MongoDB → JSON pour l'API de consultation RH.

Extraits de l'ancien ``entrypoints/api.py`` : la normalisation des documents
``candidats`` et des sous-documents ``evaluations`` est isolée ici.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional


def serialize_candidat(doc: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """Convertit un document MongoDB (avec _id ObjectId) en dict JSON-friendly."""
    if doc is None:
        return None
    doc["id"] = str(doc.pop("_id"))
    return doc


def serialize_evaluation(eval_dict: dict[str, Any]) -> dict[str, Any]:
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


__all__ = ["serialize_candidat", "serialize_evaluation"]

"""
Nœud de sourcing du pipeline LangGraph.

Extrait de l'ancien ``app/orchestration/nodes.py`` : parse le CV PDF (ou
texte), enregistre le profil dans MongoDB et vectorise dans ChromaDB.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

from app.orchestration.state import RecruitmentState

logger = logging.getLogger("smartrecrut-orchestrator")


async def node_sourcing(state: RecruitmentState) -> Dict[str, Any]:
    """
    Parse le CV PDF, enregistre le profil dans MongoDB et vectorise dans
    ChromaDB. Lit ``cv_text`` (chemin PDF ou texte) depuis l'état.

    Écrit dans l'état :
      - candidat_id, email, nom, decision_status = "SOURCED"
    """
    logger.info("=== NŒUD SOURCING ===")

    from app.agents.matching_agent import build_matching_profile, upsert_cv_embedding
    from app.agents.sourcing_agent import StructuredCV, process_pdf_cv
    from app.config.database import get_database

    cv_text = state.get("cv_text", "")
    job_description = state.get("job_description", "")

    if not cv_text:
        return {**state, "error": "cv_text is empty, cannot source.", "decision_status": "SOURCED"}

    candidate_path = Path(cv_text)
    cv_source: str = cv_text
    structured: StructuredCV
    cv_filename: str | None = None

    if candidate_path.exists() and candidate_path.is_file():
        logger.info("Traitement du fichier PDF depuis le chemin : %s", candidate_path)
        cv_source, structured = await process_pdf_cv(candidate_path)
        cv_filename = candidate_path.name
    else:
        from app.agents.sourcing_agent import extract_structured_cv_from_text
        structured = await extract_structured_cv_from_text(cv_text)

    nom = structured.nom or "Candidat"
    email = structured.email or f"cv-{uuid.uuid4().hex[:10]}@inconnu.local"
    competences = structured.competences

    db = get_database()
    candidat_uuid = uuid.uuid4()

    try:
        existing = None
        if cv_filename:
            existing = await db.candidats.find_one({"email": email, "cv_filename": cv_filename})
        if existing is None:
            existing = await db.candidats.find_one({"email": email})

        candidat_doc = {
            "uuid": str(candidat_uuid),
            "nom": nom,
            "email": email,
            "telephone": structured.telephone,
            "cv_url": cv_filename,
            "cv_filename": cv_filename,
            "cv_text": cv_source,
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
        }

        if existing is None:
            result = await db.candidats.insert_one(candidat_doc)
            candidat_oid = str(result.inserted_id)
            logger.info("Candidat créé dans MongoDB : %s (%s) [%s]", nom, email, cv_filename)
        else:
            # Candidat existant avec le même email : nouveau document pour ne
            # pas écraser le CV précédent (CV multiples par personne).
            candidat_doc = {**candidat_doc, "uuid": str(uuid.uuid4())}
            result = await db.candidats.insert_one(candidat_doc)
            candidat_oid = str(result.inserted_id)
            candidat_uuid = uuid.UUID(candidat_doc["uuid"])
            logger.info("Nouveau CV ajouté pour candidat existant : %s (%s) [%s]", nom, email, cv_filename)

        # Construit le matching_text (profil optimisé pour l'embedding).
        structured_experiences = getattr(structured, "experiences", [])
        exp_list: list[dict[str, str]] = []
        for exp in structured_experiences:
            if isinstance(exp, str):
                exp_list.append({"poste": exp, "description": "", "entreprise": ""})
            elif isinstance(exp, dict):
                exp_list.append(exp)

        candidat_profile = {
            "profil": structured.profil or "",
            "competences": competences or [],
            "experiences": exp_list,
            "diplomes": structured.diplomes or [],
            "certifications": structured.certifications or [],
        }
        matching_text = build_matching_profile(candidat_profile)

        try:
            await upsert_cv_embedding(
                cv_text=cv_source,
                matching_text=matching_text,
                nom=nom,
                email=email,
                cv_url=str(candidate_path) if candidate_path.exists() and candidate_path.is_file() else None,
                candidat_id=candidat_uuid,
                competences=competences,
                client=None,
            )
        except Exception as chroma_err:
            logger.warning("ChromaDB upsert échoué (non bloquant) : %s", str(chroma_err))

    except Exception as e:
        logger.exception("Erreur lors du sourcing MongoDB")
        return {**state, "error": f"Sourcing failed: {str(e)}", "decision_status": "SOURCED"}

    return {
        **state,
        "candidat_id": candidat_oid,
        "email": email,
        "nom": nom,
        "cv_text": cv_source,
        "job_description": job_description,
        "decision_status": "SOURCED",
        "error": None,
    }


__all__ = ["node_sourcing"]

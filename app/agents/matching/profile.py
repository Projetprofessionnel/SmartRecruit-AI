"""
Construction des profils texte pour l'embedding sémantique.

Extrait de l'ancien ``app/agents/matching_agent.py`` : génération des textes
concentrés (CV structuré, fiche de poste structurée, fiche brute) utilisés
pour produire des embeddings de meilleure qualité que le texte brut.
"""

from __future__ import annotations

import re
from typing import Any


def build_matching_profile(candidat: dict[str, Any]) -> str:
    """
    Génère un texte concentré sur la valeur métier d'un candidat.

    Le texte (profil, compétences, diplômes, expériences) est conçu pour
    produire un embedding de meilleure qualité que le texte brut du CV.
    """
    profil = candidat.get("profil") or ""
    competences = candidat.get("competences") or []
    experiences = candidat.get("experiences") or []
    diplomes = candidat.get("diplomes") or []
    certifications = candidat.get("certifications") or []

    parts = [f"Profil: {profil}"]

    if competences:
        parts.append(f"Compétences clés: {', '.join(competences)}")

    if diplomes:
        parts.append(f"Diplômes: {' | '.join(diplomes)}")

    if certifications:
        parts.append(f"Certifications: {' | '.join(certifications)}")

    if experiences:
        parts.append("Expériences professionnelles:")
        for exp in experiences:
            if isinstance(exp, dict):
                poste = exp.get("poste") or ""
                desc = exp.get("description") or ""
                entreprise = exp.get("entreprise") or ""
                if poste and desc:
                    parts.append(f"- {poste} ({entreprise}): {desc}")
                elif poste:
                    parts.append(f"- {poste} ({entreprise})")
            elif isinstance(exp, str):
                parts.append(f"- {exp}")

    return "\n".join(parts)


def build_job_matching_profile(jd_structured: dict[str, Any]) -> str:
    """
    Génère un texte concentré pour la fiche de poste structurée.

    Extrait le titre, les missions et les compétences requises pour
    produire un embedding ciblé.
    """
    titre = jd_structured.get("titre") or jd_structured.get("title") or ""
    missions = jd_structured.get("missions") or jd_structured.get("description") or ""
    competences_requises = jd_structured.get("competences_requises") or jd_structured.get("competences") or []
    profil_recherche = jd_structured.get("profil_recherche") or jd_structured.get("profil") or ""

    parts = [f"Poste: {titre}"]

    if profil_recherche:
        parts.append(f"Profil recherché: {profil_recherche}")

    parts.append("Missions:")
    if isinstance(missions, str):
        parts.append(missions)
    elif isinstance(missions, list):
        for m in missions:
            parts.append(f"- {m}")

    if competences_requises:
        if isinstance(competences_requises, list):
            parts.append(f"Compétences requises: {', '.join(competences_requises)}")
        elif isinstance(competences_requises, str):
            parts.append(f"Compétences requises: {competences_requises}")

    return "\n".join(parts)


def build_jd_profile_from_text(jd_text: str) -> str:
    """
    Reformate le texte brut d'une fiche de poste en profil structuré.

    Le format de sortie est aligné sur ``build_matching_profile`` pour
    maximiser la similarité cosinus avec les profils CV.
    """
    import logging

    logger = logging.getLogger("smartrecrut-ai-agent")

    lines = jd_text.strip().split("\n")

    titre = ""
    missions_lines: list[str] = []
    competences_lines: list[str] = []
    profil_lines: list[str] = []
    current_section = "header"

    mission_keywords = ["mission", "responsabilité", "activité", "tâche", "role", "fonction"]
    competence_keywords = ["compétence", "competence", "skill", "qualification", "prérequis", "exigence", "maîtrise"]
    profil_keywords = ["profil recherché", "profil", "formation", "diplôme", "expérience requise", "niveau"]

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        lower = stripped.lower()

        if any(kw in lower for kw in mission_keywords):
            current_section = "missions"
            continue
        if any(kw in lower for kw in competence_keywords):
            current_section = "competences"
            continue
        if any(kw in lower for kw in profil_keywords):
            current_section = "profil"
            continue

        cleaned = re.sub(r"^[\s•\-–*●■▸›»\d+\.\s]+", "", stripped).strip()
        if not cleaned or len(cleaned) < 2:
            continue

        if current_section == "header" and not titre:
            titre = cleaned
            continue

        if current_section == "missions":
            missions_lines.append(cleaned)
        elif current_section == "competences":
            competences_lines.append(cleaned)
        elif current_section == "profil":
            profil_lines.append(cleaned)

    parts = [f"Poste: {titre}"]
    if profil_lines:
        parts.append(f"Profil: {' '.join(profil_lines)}")
    if missions_lines:
        parts.append("Missions: " + " ".join(missions_lines[:5]))
    if competences_lines:
        parts.append(f"Compétences clés: {', '.join(competences_lines)}")

    result = "\n".join(parts)
    logger.info("JD profile reformatted: %d chars (was %d)", len(result), len(jd_text))
    return result

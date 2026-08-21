"""
Extraction et scoring des compétences pour le matching hybride.

Extrait de l'ancien ``app/agents/matching_agent.py`` : extraction heuristique
des compétences requises d'une fiche de poste (avec fallback par mots-clés)
et calcul du score de recouvrement (précision, pas Jaccard).
"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger("smartrecrut-ai-agent")

# Banque de mots-clés techniques courants par domaine (fallback d'extraction).
TECH_KEYWORDS: list[str] = [
    "python", "r", "sql", "machine learning", "deep learning", "tensorflow",
    "pytorch", "scikit-learn", "pandas", "numpy", "spark", "hadoop",
    "statistique", "statistiques", "modélisation", "nlp", "computer vision",
    "data mining", "etl", "power bi", "tableau", "databricks", "mlflow",
    "airflow", "docker", "kubernetes", "git", "mlops", "data engineering",
    "aws", "azure", "gcp", "google cloud", "bigquery", "redshift", "snowflake",
    "dbt", "kafka", "terraform", "ci/cd", "linux", "bash",
    "java", "javascript", "typescript", "c++", "scala", "go", "rust",
    "api", "rest", "graphql", "microservices", "agile", "scrum",
    "communication", "travail d'équipe", "autonomie", "rigueur",
    "résolution de problèmes", "analyse", "synthèse",
]


def extract_skills_keyword_fallback(jd_text: str) -> list[str]:
    """
    Scanne le texte JD pour trouver les mots-clés techniques connus.

    Fallback utile quand le PDF n'a pas d'en-têtes de section standards.
    """
    if not jd_text:
        return []

    text_lower = jd_text.lower()
    found: list[str] = []
    for kw in TECH_KEYWORDS:
        if kw in text_lower:
            found.append(kw)
    return found


def extract_skills_from_jd_text(jd_text: str) -> list[str]:
    """
    Extraction heuristique des compétences requises depuis le texte brut d'une
    fiche de poste.

    Cherche les sections "Compétences", "Compétences requises", "Skills",
    "Profil recherché" et extrait les mots-clés (lignes, puces ou liste
    séparée par virgules). Repli sur ``extract_skills_keyword_fallback``
    si l'extraction par section ne donne rien.
    """
    if not jd_text:
        return []

    lines = jd_text.split("\n")
    skills: list[str] = []
    in_skills_section = False
    skill_keywords = [
        "competence", "competences", "skills", "competences requises",
        "competences techniques", "profil recherche", "qualifications",
        "prerequis", "exigences", "requirements",
        "compétence", "compétences", "compétences requises",
        "compétences techniques", "profil recherché", "prérequis",
    ]

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        lower = stripped.lower()

        if any(kw in lower for kw in skill_keywords):
            in_skills_section = True
            # La ligne contient déjà des compétences (ex: "Compétences: Python, SQL").
            for sep in [":", ":", "-"]:
                if sep in stripped:
                    after_sep = stripped.split(sep, 1)[-1].strip()
                    if after_sep and len(after_sep) > 2:
                        for item in re.split(r"[,;•●■]", after_sep):
                            item = item.strip().rstrip(".")
                            if item and len(item) > 1:
                                skills.append(item)
                        in_skills_section = False
                    break
            continue

        if in_skills_section and any(
            kw in lower for kw in [
                "mission", "responsabilite", "formation", "diplome",
                "experience", "avantages", "salaire", "type de contrat",
                "pour postuler", "contact", "entreprise",
            ]
        ):
            in_skills_section = False
            continue

        if in_skills_section:
            cleaned_line = re.sub(r"^[\s•\-–*●■▸›»\d+\.\s]+", "", stripped).strip()
            if cleaned_line and len(cleaned_line) > 1:
                if "," in cleaned_line:
                    for item in re.split(r"[,;]", cleaned_line):
                        item = item.strip().rstrip(".")
                        if item and len(item) > 1:
                            skills.append(item)
                else:
                    skills.append(cleaned_line.rstrip("."))

    if not skills:
        skills = extract_skills_keyword_fallback(jd_text)

    # Déduplication en préservant l'ordre.
    seen = set()
    unique_skills: list[str] = []
    for s in skills:
        s_lower = s.lower()
        if s_lower not in seen:
            seen.add(s_lower)
            unique_skills.append(s)

    logger.info(
        "Extraction heuristique JD: %d competences requises trouvees (%s...)",
        len(unique_skills),
        ", ".join(unique_skills[:5]),
    )
    return unique_skills


def compute_skills_score(
    candidate_skills: list[str],
    required_skills: list[str],
) -> float:
    """
    Score de recouvrement des compétences : PRÉCISION, pas Jaccard.

    score = |compétences requises couvertes par le candidat| / |compétences requises|

    Le Jaccard (intersection / union) pénalisait les CV riches en compétences
    hors périmètre et retombait souvent à 0.0.

    Returns:
        Un float dans [0.0, 1.0].
    """
    if not required_skills:
        return 0.0
    if not candidate_skills:
        return 0.0

    def _normalize(skills: list[str]) -> set[str]:
        normalized = set()
        for s in skills:
            s = s.lower().strip()
            s = re.sub(r"\s*\(.*?\)\s*", "", s).strip()
            if s:
                normalized.add(s)
        return normalized

    cand_set = _normalize(candidate_skills)
    req_set = _normalize(required_skills)

    intersection = cand_set & req_set
    return round(len(intersection) / max(1, len(req_set)), 4)

"""
Module canonique de l'agent de matching sémantique hybride.

Point d'entrée historique du paquet ``app.agents.matching``. La logique a été
réorganisée par responsabilité :

- ``profile.py``     → construction des profils texte pour l'embedding
- ``skills.py``      → extraction heuristique et scoring des compétences
- ``embeddings.py``  → modèle d'embedding et similarité cosinus
- ``matcher.py``     → score hybride, upsert ChromaDB, interrogation shortlist

Ce module réexporte les symboles publics (et les helpers utilisés par les
consommateurs internes) pour conserver une compatibilité totale avec les
imports existants (``app.agents.matching_agent``).
"""

from __future__ import annotations

from app.agents.matching.embeddings import compute_cosine_similarity
from app.agents.matching.matcher import (
    SHORTLIST_THRESHOLD,
    WEIGHT_SKILLS,
    WEIGHT_VECTOR,
    MatchedCV,
    calculate_matching_score,
    compute_matching_score_direct,
    match_job_description,
    upsert_cv_embedding,
)
from app.agents.matching.profile import (
    build_jd_profile_from_text,
    build_job_matching_profile,
    build_matching_profile,
)
from app.agents.matching.skills import (
    compute_skills_score,
    extract_skills_from_jd_text,
    extract_skills_keyword_fallback,
)

# Alias rétrocompatible.
match_cv_with_jd = match_job_description

__all__ = [
    "SHORTLIST_THRESHOLD",
    "WEIGHT_SKILLS",
    "WEIGHT_VECTOR",
    "MatchedCV",
    "build_jd_profile_from_text",
    "build_job_matching_profile",
    "build_matching_profile",
    "calculate_matching_score",
    "compute_cosine_similarity",
    "compute_matching_score_direct",
    "compute_skills_score",
    "extract_skills_from_jd_text",
    "extract_skills_keyword_fallback",
    "match_cv_with_jd",
    "match_job_description",
    "upsert_cv_embedding",
]

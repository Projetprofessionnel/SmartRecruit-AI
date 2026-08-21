"""Paquet d'agent de matching sémantique hybride (vectoriel + compétences)."""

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
)

__all__ = [
    "SHORTLIST_THRESHOLD",
    "WEIGHT_SKILLS",
    "WEIGHT_VECTOR",
    "MatchedCV",
    "build_jd_profile_from_text",
    "build_job_matching_profile",
    "build_matching_profile",
    "calculate_matching_score",
    "compute_matching_score_direct",
    "compute_skills_score",
    "extract_skills_from_jd_text",
    "match_job_description",
    "upsert_cv_embedding",
]

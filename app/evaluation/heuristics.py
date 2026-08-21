"""
Fallback heuristique de l'évaluation NLP/ML.

Extrait de l'ancien ``app/evaluation/nlp_evaluator.py`` : règles simples
basées sur la densité lexicale, la longueur des phrases et la présence de
mots-clés (technique, soft skills, argumentation) pour produire des scores
en l'absence du modèle ``.pkl``.
"""

from __future__ import annotations

import re

from app.evaluation.transcript import avg_sentence_len, clamp_score, split_transcript
from app.evaluation.types import EvaluationScores

# Mots-clés techniques pour détecter le niveau de maîtrise
_TECH_KEYWORDS = {
    "python", "docker", "kubernetes", "aws", "gcp", "azure", "linux",
    "sql", "postgres", "mongodb", "redis", "fastapi", "django", "flask",
    "react", "angular", "vue", "node", "typescript", "javascript",
    "git", "ci/cd", "jenkins", "github", "terraform", "ansible",
    "machine learning", "deep learning", "nlp", "tensorflow", "pytorch",
    "api", "rest", "graphql", "microservices", "kafka", "rabbitmq",
    "agile", "scrum", "kanban", "jira", "confluence",
}

# Mots-clés soft skills
_SOFTSKILL_KEYWORDS = {
    "équipe", "team", "collaboration", "communication", "leadership",
    "gestion", "management", "projet", "project", "présentation",
    "client", "stakeholder", "négociation", "résolution", "problème",
    "autonome", "initiative", "créativité", "adaptation", "flexibilité",
    "mentorat", "formation", "coaching",
}

# Mots-clés argumentation
_ARGUMENTATION_KEYWORDS = {
    "parce que", "car", "en effet", "donc", "ainsi", "par conséquent",
    "cependant", "néanmoins", "toutefois", "d'une part", "d'autre part",
    "premièrement", "deuxièmement", "en conclusion", "pour illustrer",
    "par exemple", "c'est-à-dire", "autrement dit",
}

# Indicateurs de faiblesse (hésitations, imprécision)
_WEAKNESS_INDICATORS = [
    (r"\b(?:euh|hum|hein|ben|bah)\b", "Hésitations fréquentes"),
    (r"\b(?:je sais pas|j'sais pas|je ne sais pas)\b", "Manque d'assurance sur certains sujets"),
    (r"\b(?:peut-être|je crois|il me semble|je pense)\b", "Réponses parfois imprécises"),
    (r"\b(?:un peu|à peu près|environ|genre)\b", "Vocabulaire approximatif"),
]

# Seuils de synthèse (scores moyens)
_SYNTHESE_HIGH = (
    "Profil prometteur. Le candidat s'exprime clairement et semble maîtriser "
    "les sujets abordés."
)
_SYNTHESE_MID = (
    "Entretien satisfaisant. Le candidat a répondu aux questions de manière "
    "correcte sans se démarquer particulièrement."
)
_SYNTHESE_LOW = (
    "Entretien perfectible. Certains axes d'amélioration sont à noter, "
    "notamment sur la précision des réponses."
)


def count_keyword_matches(text: str, keywords: set[str]) -> int:
    """Compte combien de mots-clés distincts apparaissent dans le texte."""
    text_lower = text.lower()
    count = 0
    for kw in keywords:
        if kw in text_lower:
            count += 1
    return count


def heuristic_evaluate(transcript: str) -> EvaluationScores:
    """
    Évaluation heuristique de secours (fallback).

    Utilise des règles simples basées sur :
    - La longueur et la densité du discours candidat
    - La présence de mots-clés techniques
    - Les marqueurs de soft skills et d'argumentation
    - Les indicateurs de faiblesse

    Retourne des scores entre 0.0 et 10.0, centrés autour de 5.0.
    """
    agent_text, candidat_text = split_transcript(transcript)

    if not candidat_text or len(candidat_text) < 50:
        return EvaluationScores(
            score_pertinence=3.0,
            score_clarte=3.0,
            score_coherence=3.0,
            score_maitrise_technique=3.0,
            score_soft_skills=3.0,
            score_argumentation=3.0,
            forces=[],
            faiblesses=["Transcription trop courte pour une évaluation fiable."],
            synthese="Entretien trop bref. Impossible d'évaluer précisément le candidat.",
        )

    # --- Métriques de base ---
    word_count = len(candidat_text.split())
    avg_sentence_length = avg_sentence_len(candidat_text)

    # --- Score pertinence (0-10) ---
    # Basé sur la densité d'information : mots uniques / mots totaux
    unique_words = len(set(candidat_text.lower().split()))
    lexical_density = unique_words / max(word_count, 1)
    pertinence = clamp_score(lexical_density * 12.0)  # ~0.3-0.6 → 3.6-7.2

    # --- Score clarté (0-10) ---
    # Basé sur la longueur moyenne de phrase (trop court = haché, trop long = confus)
    if 10 <= avg_sentence_length <= 25:
        clarte = 7.0
    elif 5 <= avg_sentence_length <= 35:
        clarte = 5.5
    else:
        clarte = 4.0

    # --- Score cohérence (0-10) ---
    # Basé sur la présence de mots de liaison / connecteurs logiques
    connector_count = count_keyword_matches(candidat_text, _ARGUMENTATION_KEYWORDS)
    coherence = clamp_score(5.0 + connector_count * 0.8)

    # --- Score maîtrise technique (0-10) ---
    tech_count = count_keyword_matches(candidat_text, _TECH_KEYWORDS)
    maitrise_technique = clamp_score(4.0 + tech_count * 0.6)

    # --- Score soft skills (0-10) ---
    soft_count = count_keyword_matches(candidat_text, _SOFTSKILL_KEYWORDS)
    soft_skills = clamp_score(4.0 + soft_count * 0.7)

    # --- Score argumentation (0-10) ---
    arg_count = count_keyword_matches(candidat_text, _ARGUMENTATION_KEYWORDS)
    argumentation = clamp_score(4.0 + arg_count * 0.7)

    # --- Forces ---
    forces: list[str] = []
    if tech_count >= 4:
        forces.append(f"Bon vocabulaire technique ({tech_count} termes détectés)")
    if soft_count >= 3:
        forces.append("Bonne démonstration de compétences interpersonnelles")
    if arg_count >= 4:
        forces.append("Argumentation structurée avec connecteurs logiques")
    if len(candidat_text) > 500:
        forces.append("Réponses développées et détaillées")
    if not forces:
        forces.append("Entretien mené normalement, sans point saillant particulier")

    # --- Faiblesses ---
    faiblesses: list[str] = []
    for pattern, description in _WEAKNESS_INDICATORS:
        matches = len(re.findall(pattern, candidat_text, re.IGNORECASE))
        if matches >= 3:
            faiblesses.append(f"{description} ({matches} occurrences)")
    if len(candidat_text) < 200:
        faiblesses.append("Discours candidat très court — évaluation peu fiable")
    if not faiblesses:
        faiblesses.append("Aucune faiblesse majeure détectée automatiquement")

    # --- Synthèse ---
    avg_score = (pertinence + clarte + coherence + maitrise_technique + soft_skills + argumentation) / 6
    if avg_score >= 7:
        synthese = _SYNTHESE_HIGH
    elif avg_score >= 5:
        synthese = _SYNTHESE_MID
    else:
        synthese = _SYNTHESE_LOW

    return EvaluationScores(
        score_pertinence=round(pertinence, 1),
        score_clarte=round(clarte, 1),
        score_coherence=round(coherence, 1),
        score_maitrise_technique=round(maitrise_technique, 1),
        score_soft_skills=round(soft_skills, 1),
        score_argumentation=round(argumentation, 1),
        forces=forces,
        faiblesses=faiblesses,
        synthese=synthese,
    )


__all__ = [
    "count_keyword_matches",
    "heuristic_evaluate",
]

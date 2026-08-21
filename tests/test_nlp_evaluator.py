"""
Tests de l'évaluateur NLP/ML (app.evaluation.*) après refactorisation.

Couvre :
- les helpers de segmentation des tours de parole ;
- le fallback heuristique (scores, forces, faiblesses, synthèse) ;
- CustomMLEvaluator.evaluate_transcript (fallback, sans modèle .pkl) ;
- la rétrocompatibilité du module canonique app.evaluation.nlp_evaluator.
"""

from __future__ import annotations

import pytest

from app.evaluation.heuristics import heuristic_evaluate
from app.evaluation.transcript import avg_sentence_len, clamp_score, split_transcript
from app.evaluation.types import EvaluationScores


# ---------------------------------------------------------------------------
# Segmentation des tours de parole
# ---------------------------------------------------------------------------


def test_split_transcript_marqueurs() -> None:
    transcript = (
        "AGENT: Bonjour, présentez-vous.\n"
        "CANDIDAT: Je suis data scientist.\n"
        "AGENT: Quelles sont vos compétences ?\n"
        "CANDIDAT: Python et SQL.\n"
    )
    agent_text, candidat_text = split_transcript(transcript)
    assert "Bonjour, présentez-vous." in agent_text
    assert "Quelles sont vos compétences ?" in agent_text
    assert "Je suis data scientist." in candidat_text
    assert "Python et SQL." in candidat_text


def test_split_transcript_fallback_alternance() -> None:
    agent_text, candidat_text = split_transcript("Q1\nR1\nQ2\nR2")
    assert "Q1" in agent_text and "Q2" in agent_text
    assert "R1" in candidat_text and "R2" in candidat_text


def test_split_transcript_vide() -> None:
    assert split_transcript("") == ("", "")
    assert split_transcript("   ") == ("", "")


# ---------------------------------------------------------------------------
# Helpers arithmétiques
# ---------------------------------------------------------------------------


def test_avg_sentence_len() -> None:
    # "Une phrase" = 2 mots ; "Deux phrases ici" = 3 mots → moyenne (2+3)/2 = 2.5
    assert avg_sentence_len("Une phrase. Deux phrases ici.") == pytest.approx(2.5)
    assert avg_sentence_len("") == 0.0


def test_clamp_score() -> None:
    assert clamp_score(12.0) == 10.0
    assert clamp_score(-1.0) == 1.0
    assert clamp_score(5.0) == 5.0
    assert clamp_score(8.0, lo=0.0, hi=7.0) == 7.0


# ---------------------------------------------------------------------------
# Fallback heuristique
# ---------------------------------------------------------------------------


def test_heuristic_transcription_trop_courte() -> None:
    result = heuristic_evaluate("Salut")
    assert isinstance(result, EvaluationScores)
    assert result.score_pertinence == 3.0
    assert "Transcription trop courte" in result.faiblesses[0]


def test_heuristic_transcription_technique() -> None:
    transcript = (
        "AGENT: Parlez-moi de vos projets.\n"
        "CANDIDAT: J'ai travaillé sur le machine learning et le deep learning "
        "avec python, pytorch et docker. Nous avons déployé une API REST en "
        "équipe. Par exemple, pour illustrer, le modèle atteignait 90% de "
        "précision, donc j'ai organisé la présentation au client. "
        "En conclusion, ce projet m'a appris la gestion et la communication."
    )
    result = heuristic_evaluate(transcript)
    assert 1.0 <= result.score_pertinence <= 10.0
    assert 1.0 <= result.score_maitrise_technique <= 10.0
    assert result.forces
    assert result.faiblesses
    assert result.synthese


def test_heuristic_not_empty_for_realistic() -> None:
    transcript = (
        "AGENT: Bonjour.\n"
        "CANDIDAT: Bonjour, je suis ingénieur data avec cinq ans d'expérience "
        "en modélisation. J'ai utilisé python, sql et des modèles de machine "
        "learning en production. J'ai mené des projets en équipe et je suis "
        "autonome. Par exemple, j'ai réduit les coûts de 30% grâce à "
        "l'optimisation des pipelines."
    )
    result = heuristic_evaluate(transcript)
    assert isinstance(result, EvaluationScores)
    assert result.to_dict()["score_pertinence"] == result.score_pertinence


# ---------------------------------------------------------------------------
# CustomMLEvaluator (fallback sans .pkl)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_evaluate_transcript_fallback() -> None:
    from app.evaluation.model import CustomMLEvaluator

    evaluator = CustomMLEvaluator()
    result = await evaluator.evaluate_transcript("  ")
    assert result["score_pertinence"] == 0.0
    assert result["faiblesses"] == ["Transcription vide."]

    result2 = await evaluator.evaluate_transcript(
        "AGENT: Q\nCANDIDAT: Réponse développée avec python, sql et machine "
        "learning, en équipe, avec des connecteurs logiques donc en conclusion."
    )
    assert set(
        ["score_pertinence", "score_clarte", "score_coherence",
         "score_maitrise_technique", "score_soft_skills", "score_argumentation"]
    ) <= set(result2)
    assert isinstance(result2["forces"], list)


# ---------------------------------------------------------------------------
# Rétrocompatibilité du module canonique
# ---------------------------------------------------------------------------


def test_nlp_evaluator_canonique_reexports() -> None:
    import app.evaluation.nlp_evaluator as canon

    for symbol in [
        "CustomMLEvaluator",
        "EvaluationScores",
        "get_evaluator",
        "preload_evaluator",
        "_split_transcript",
        "_avg_sentence_len",
        "_clamp_score",
        "_count_keyword_matches",
        "_heuristic_evaluate",
        "_TECH_KEYWORDS",
        "_SOFTSKILL_KEYWORDS",
        "_ARGUMENTATION_KEYWORDS",
        "_WEAKNESS_INDICATORS",
        "_AGENT_PATTERNS",
        "_AGENT_RE",
        "_CANDIDAT_PATTERNS",
        "_CANDIDAT_RE",
    ]:
        assert hasattr(canon, symbol), f"symbole manquant: {symbol}"


def test_evaluation_package_reexports() -> None:
    import app.evaluation as package

    assert package.CustomMLEvaluator
    assert package.EvaluationScores
    assert package.get_evaluator
    assert package.preload_evaluator

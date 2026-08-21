"""
Tests du service RAG Few-Shot (app/services/rag/*) et des utilitaires
partagés (app/utils/*) qui ont été extraits des fichiers d'agents.

Couvre :
- l'extraction des paires Q/R d'une transcription (qa_extraction) ;
- les types BenchmarkCase et RagContext (formatage Few-Shot) ;
- la normalisation des scores (benchmarks) ;
- le chargement du fichier réel de benchmarks ;
- la conversion distance → similarité (embeddings) ;
- les utilitaires vectoriels et textuels centralisés.
"""

from __future__ import annotations

import numpy as np
import pytest

from app.services.rag.embeddings import distance_to_similarity
from app.services.rag.qa_extraction import extract_qa_pairs
from app.services.rag.types import BenchmarkCase, RagContext


# ---------------------------------------------------------------------------
# Extraction Q/R (transcriptions LiveKit)
# ---------------------------------------------------------------------------


def test_extract_qa_pairs_marqueurs_classiques() -> None:
    transcript = (
        "AGENT: Bonjour, parlez-moi de votre expérience.\n"
        "CANDIDAT: J'ai travaillé 5 ans en data.\n"
        "AGENT: Quelles sont vos compétences ?\n"
        "CANDIDAT: Python et SQL.\n"
    )
    pairs = extract_qa_pairs(transcript)
    assert len(pairs) == 2
    assert pairs[0]["question"] == "Bonjour, parlez-moi de votre expérience."
    assert pairs[0]["reponse"] == "J'ai travaillé 5 ans en data."
    assert pairs[1]["question"] == "Quelles sont vos compétences ?"
    assert pairs[1]["reponse"] == "Python et SQL."


def test_extract_qa_pairs_segments_fusionnes() -> None:
    """Deux segments consécutifs d'un même locuteur sont fusionnés."""
    transcript = (
        "AGENT: Première question ?\n"
        "CANDIDAT: Première réponse.\n"
        "CANDIDAT: Je complète.\n"
    )
    pairs = extract_qa_pairs(transcript)
    assert len(pairs) == 1
    assert pairs[0]["reponse"] == "Première réponse. Je complète."


def test_extract_qa_pairs_fallback_alternance() -> None:
    """Sans marqueurs, l'alternance ligne à ligne est utilisée."""
    pairs = extract_qa_pairs("Question 1\nRéponse 1\nQuestion 2\nRéponse 2")
    assert len(pairs) == 2
    assert pairs[0] == {"question": "Question 1", "reponse": "Réponse 1"}


def test_extract_qa_pairs_vide() -> None:
    assert extract_qa_pairs("") == []
    assert extract_qa_pairs("   \n  ") == []
    assert extract_qa_pairs(None) == []  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Types RAG : BenchmarkCase et RagContext
# ---------------------------------------------------------------------------


def _case() -> BenchmarkCase:
    return BenchmarkCase(
        id="bench-1",
        question="Pourquoi voulez-vous ce poste ?",
        reference_answer="Parce que je suis passionné de data.",
        scores={
            "score_pertinence": 8.5,
            "score_clarte": 7.0,
            "score_coherence": 6.0,
            "score_maitrise_technique": 5.0,
            "score_soft_skills": 4.0,
            "score_argumentation": 3.0,
        },
        justification="Bonne réponse générale.",
    )


def test_benchmark_case_few_shot_example() -> None:
    text = _case().to_few_shot_example()
    assert "CAS ÉTALONNÉ : bench-1" in text
    assert "Pourquoi voulez-vous ce poste ?" in text
    assert "Pertinence : 8.5/10" in text
    assert "Justification : Bonne réponse générale." in text
    assert "FIN DU CAS ÉTALONNÉ" in text


def test_rag_context_few_shot_block() -> None:
    ctx = RagContext(question="Q", similar_cases=[_case()])
    block = ctx.to_few_shot_prompt_block()
    assert "cas étalonnés les plus proches" in block
    assert "CAS ÉTALONNÉ : bench-1" in block
    assert "Consigne : Évalue la réponse" in block


def test_rag_context_sans_cas() -> None:
    ctx = RagContext(question="Q")
    assert ctx.to_few_shot_prompt_block() == ""


# ---------------------------------------------------------------------------
# Benchmarks : normalisation des scores et chargement du fichier réel
# ---------------------------------------------------------------------------


def test_extract_benchmark_scores_canonique() -> None:
    from app.services.rag.benchmarks import extract_benchmark_scores

    scores = extract_benchmark_scores(
        {
            "score_pertinence": 9.0,
            "score_clarte": "8.0",
            "score_maitrise_technique": "invalide",
        }
    )
    assert scores["score_pertinence"] == 9.0
    assert scores["score_clarte"] == 8.0
    assert scores["score_maitrise_technique"] == 0.0
    assert set(scores) == {
        "score_pertinence",
        "score_clarte",
        "score_coherence",
        "score_maitrise_technique",
        "score_soft_skills",
        "score_argumentation",
    }


def test_extract_benchmark_scores_legacy() -> None:
    from app.services.rag.benchmarks import extract_benchmark_scores

    scores = extract_benchmark_scores(
        {
            "pertinence": 7.0,
            "clarte": 6.0,
            "coherence": 5.0,
            "maitrise_technique": 4.0,
            "soft_skills": 3.0,
            "capacite_argumentation": 2.0,
        }
    )
    assert scores["score_pertinence"] == 7.0
    assert scores["score_argumentation"] == 2.0


def test_load_benchmarks_from_disk_fichier_reel() -> None:
    """Le fichier réel des benchmarks doit exister et être lisible."""
    from app.services.rag.benchmarks import load_benchmarks_from_disk

    benchmarks = load_benchmarks_from_disk()
    assert len(benchmarks) > 0
    first = benchmarks[0]
    assert first.get("question")
    assert first.get("reference_answer") or first.get("reponse_candidat")


# ---------------------------------------------------------------------------
# Embeddings RAG : distance → similarité
# ---------------------------------------------------------------------------


def test_distance_to_similarity() -> None:
    # cos = 1 − d²/2 : d=0 → 1 ; d=1 → 0.5 ; d=2 → −1
    assert distance_to_similarity(0.0) == pytest.approx(1.0)
    assert distance_to_similarity(1.0) == pytest.approx(0.5)
    assert distance_to_similarity(2.0) == pytest.approx(-1.0)


def test_distance_to_similarity_borne() -> None:
    assert distance_to_similarity(10.0) == pytest.approx(-1.0)  # borné bas
    assert -1.0 <= distance_to_similarity(-3.0) <= 1.0


# ---------------------------------------------------------------------------
# Utilitaires vectoriels (app/utils/vector_utils.py)
# ---------------------------------------------------------------------------


def test_as_1d_float32_vector_aplati() -> None:
    from app.utils.vector_utils import as_1d_float32_vector

    vec = as_1d_float32_vector(np.zeros((2, 3), dtype=np.float32))
    assert vec.ndim == 1
    assert vec.shape == (6,)
    assert vec.dtype == np.float32


def test_cosine_similarity_unitaire() -> None:
    from app.utils.vector_utils import cosine_similarity

    a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    assert cosine_similarity(a, a) == pytest.approx(1.0)
    assert cosine_similarity(a, b) == pytest.approx(0.0)


def test_cosine_similarity_vecteur_nul() -> None:
    from app.utils.vector_utils import cosine_similarity

    zero = np.zeros(3, dtype=np.float32)
    a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    assert cosine_similarity(zero, a) == 0.0
    assert cosine_similarity(a, zero) == 0.0


# ---------------------------------------------------------------------------
# Utilitaires texte (app/utils/text_utils.py)
# ---------------------------------------------------------------------------


def test_normalize_text_utilitaire() -> None:
    from app.utils.text_utils import normalize_text

    assert normalize_text("  a   b  ") == "a b"
    assert normalize_text("ligne1\n\n\nligne2") == "ligne1\n\nligne2"
    assert normalize_text("  ") == ""
    assert normalize_text("") == ""

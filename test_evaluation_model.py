"""
Test isolé de l'évaluation via le modèle LLM (Gemini).

Vérifie que le LLM d'évaluation RAG Few-Shot fonctionne AVANT de relancer
le système complet :
  1. Vérifie que GOOGLE_API_KEY est définie.
  2. Construit le prompt d'évaluation réel (SYSTEM_PROMPT + question/réponse).
  3. Appelle Gemini et affiche la réponse brute.
  4. Parse le JSON et valide les 6 scores (0-10).
  5. (Optionnel --with-rag) : teste _evaluate_single_qa avec le vrai contexte
     RAG ChromaDB.

Aucune persistance MongoDB — aucun candidat créé/modifié.

Usage :
  python test_evaluation_model.py
  python test_evaluation_model.py --with-rag
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# Charge .env à la racine du projet
_ENV_PATH = Path(__file__).resolve().parent / ".env"
if _ENV_PATH.exists():
    load_dotenv(dotenv_path=_ENV_PATH)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("test-eval-model")

SCORE_KEYS = [
    "score_pertinence", "score_clarte", "score_coherence",
    "score_maitrise_technique", "score_soft_skills", "score_argumentation",
]


# ---------------------------------------------------------------------------
# Échantillon de test (réaliste, entretien Data Scientist)
# ---------------------------------------------------------------------------

TEST_QUESTION = (
    "Pouvez-vous nous parler de votre expérience avec le machine learning "
    "et me donner un exemple concret de projet que vous avez mené ?"
)

TEST_REPONSE = (
    "J'ai travaillé pendant 3 ans sur des projets de machine learning en "
    "entreprise. Le projet le plus significatif était la mise en place d'un "
    "modèle de prédiction de churn pour une plateforme e-commerce. "
    "J'ai utilisé Python avec scikit-learn et XGBoost, j'ai fait de la "
    "feature engineering, et le modèle a atteint une précision de 87% sur "
    "le jeu de test. Ensuite je l'ai déployé avec FastAPI et Docker."
)


# ---------------------------------------------------------------------------
# Test 1 : appel direct au LLM d'évaluation (sans ChromaDB)
# ---------------------------------------------------------------------------

async def test_direct_llm() -> dict:
    """
    Appel direct au LLM d'évaluation (Gemini) avec le vrai SYSTEM_PROMPT.

    N'utilise PAS ChromaDB : le contexte RAG est vide (équivalent à une
    question sans référence Few-Shot). Vérifie que le modèle retourne bien
    un JSON valide avec les 6 scores.
    """
    from app.infrastructure.providers.gemini_llm import build_evaluation_llm
    from app.agents.evaluation_agent import (
        SYSTEM_PROMPT,
        _build_evaluation_prompt,
        _extract_json_object,
    )
    from app.services.eval_rag_service import RagContext

    llm = build_evaluation_llm()
    model_name = os.getenv("GEMINI_EVAL_MODEL", "gemini-3.5-flash")
    logger.info("Test direct LLM — modèle=%s", model_name)

    # Contexte RAG vide (pas de ChromaDB nécessaire)
    rag_context = RagContext(question=TEST_QUESTION, similar_cases=[])
    prompt = _build_evaluation_prompt(TEST_QUESTION, TEST_REPONSE, rag_context)

    logger.info("Envoi de la requête à Gemini... (peut prendre ~5-30s)")
    raw_text = await llm.generate(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=prompt,
    )

    logger.info("Réponse brute reçue (%d caractères).", len(raw_text))
    print("\n" + "=" * 70)
    print("RÉPONSE BRUTE DU MODÈLE")
    print("=" * 70)
    print(raw_text)
    print("=" * 70)

    # Parse et valide le JSON
    json_str = _extract_json_object(raw_text)
    parsed = json.loads(json_str)

    missing = [k for k in SCORE_KEYS if k not in parsed]
    if missing:
        raise ValueError(f"Clés de score manquantes : {missing}")

    scores: dict[str, float] = {}
    for key in SCORE_KEYS:
        try:
            val = float(parsed[key])
        except (TypeError, ValueError) as e:
            raise ValueError(f"Score {key} non numérique : {parsed[key]!r}") from e
        if not (0.0 <= val <= 10.0):
            raise ValueError(f"Score {key} hors bornes [0,10] : {val}")
        scores[key] = val

    moyenne = sum(scores.values()) / len(scores)

    print("\n" + "=" * 70)
    print("SCORES PARSÉS ET VALIDÉS ✅")
    print("=" * 70)
    for key in SCORE_KEYS:
        print(f"  {key:<28} : {scores[key]:.2f}/10")
    print(f"  {'moyenne':<28} : {moyenne:.2f}/10")
    print(f"  {'commentaire':<28} : {str(parsed.get('commentaire', ''))[:120]}")
    forces = parsed.get("forces", [])
    faiblesses = parsed.get("faiblesses", [])
    print(f"  {'forces':<28} : {forces[:3]}")
    print(f"  {'faiblesses':<28} : {faiblesses[:3]}")
    print("=" * 70)

    return parsed


# ---------------------------------------------------------------------------
# Test 2 (optionnel) : évaluation complète Q/R avec RAG ChromaDB
# ---------------------------------------------------------------------------

async def test_full_qa_evaluation() -> dict:
    from app.agents.evaluation_agent import _evaluate_single_qa
    from app.services.eval_rag_service import ensure_benchmarks_indexed

    logger.info("Indexation des benchmarks RAG (ChromaDB)...")
    indexed = ensure_benchmarks_indexed()
    logger.info("Benchmarks indexés : %s", indexed)

    logger.info("Évaluation complète Q/R (RAG Few-Shot)...")
    result = await _evaluate_single_qa(
        question=TEST_QUESTION,
        reponse=TEST_REPONSE,
    )

    print("\n" + "=" * 70)
    print("ÉVALUATION COMPLÈTE (RAG + LLM)")
    print("=" * 70)
    print(f"  Question          : {result.question[:80]}")
    print(f"  Cas RAG trouvés   : {len(result.rag_context.similar_cases)}")
    for i, case in enumerate(result.rag_context.similar_cases, 1):
        print(f"    {i}. {case.id} — similarité={case.similarity:.3f} — {case.question[:60]}")
    if result.is_evaluated():
        for key in SCORE_KEYS:
            print(f"  {key:<28} : {result.to_scores_dict().get(key):.2f}/10")
        print(f"  {'moyenne':<28} : {result.moyenne():.2f}/10")
        print(f"  {'commentaire':<28} : {result.commentaire[:150]}")
        print("  Résultat              : ✅ ÉVALUÉE")
    else:
        print(f"  Résultat              : ❌ NON ÉVALUÉE — {result.evaluation_error[:150]}")
    print("=" * 70)

    if not result.is_evaluated():
        raise RuntimeError(f"L'évaluation a échoué : {result.evaluation_error}")

    return {
        "scores": result.to_scores_dict(),
        "moyenne": result.moyenne(),
        "rag_cases": len(result.rag_context.similar_cases),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main() -> None:
    parser = argparse.ArgumentParser(description="Test isolé de l'évaluation LLM")
    parser.add_argument(
        "--with-rag",
        action="store_true",
        help="Teste aussi l'évaluation complète avec le contexte RAG ChromaDB",
    )
    args = parser.parse_args()

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        logger.error(
            "GOOGLE_API_KEY non définie. Vérifie que le fichier .env à la "
            "racine du projet contient GOOGLE_API_KEY=..."
        )
        sys.exit(1)
    logger.info("GOOGLE_API_KEY détectée (%s...)", api_key[:6])

    # Test 1 : appel direct au modèle d'évaluation
    direct = await test_direct_llm()
    avg = sum(float(direct[k]) for k in SCORE_KEYS) / len(SCORE_KEYS)
    logger.info("Test direct LLM : OK ✅ (6 scores valides, moyenne=%.2f)", avg)

    # Test 2 (optionnel) : évaluation complète avec RAG
    if args.with_rag:
        full = await test_full_qa_evaluation()
        logger.info("Test complet RAG+LLM : OK ✅ (moyenne=%.2f, %d cas RAG)",
                    full["moyenne"], full["rag_cases"])

    print("\n✅ L'ÉVALUATION VIA LE MODÈLE FONCTIONNE CORRECTEMENT.")


if __name__ == "__main__":
    asyncio.run(main())

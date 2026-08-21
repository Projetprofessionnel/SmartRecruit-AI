"""
Tests de l'agent d'évaluation RAG Few-Shot (app.agents.evaluation.*).

Couvre :
- les types (QuestionEvaluation, EvaluationReport) et le barème de recommandation ;
- le parsing JSON / extraction de scores (prompts) ;
- le flux complet ``evaluate_interview`` (verrou, garde de ré-exécution, persistance) ;
- la compatibilité du module canonique ``app.agents.evaluation_agent``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.agents.evaluation.types import (
    EvaluationReport,
    QuestionEvaluation,
    _compute_recommandation_fallback,
    _normalize_recommandation,
)
from app.services.rag.types import RagContext


# ---------------------------------------------------------------------------
# QuestionEvaluation / EvaluationReport / recommandation
# ---------------------------------------------------------------------------


def _evaluated(question: str = "Quelle est votre expérience ?", base: float = 7.0) -> QuestionEvaluation:
    return QuestionEvaluation(
        question=question,
        reponse="J'ai travaillé 5 ans en data science.",
        rag_context=RagContext(question=question),
        score_pertinence=base,
        score_clarte=base,
        score_coherence=base,
        score_maitrise_technique=base,
        score_soft_skills=base,
        score_argumentation=base,
        commentaire="Bon.",
        forces=["Clarté"],
        faiblesses=["Pas d'exemple"],
    )


def test_question_evaluation_moyenne_ignore_scores_none() -> None:
    qa = QuestionEvaluation(
        question="Q",
        reponse="R",
        rag_context=RagContext(question="Q"),
        score_pertinence=8.0,
        score_clarte=None,
        score_coherence=None,
        score_maitrise_technique=None,
        score_soft_skills=None,
        score_argumentation=None,
    )
    assert qa.is_evaluated() is False
    assert qa.moyenne() == 8.0


def test_question_evaluation_moyenne_complete() -> None:
    qa = _evaluated(base=6.0)
    assert qa.is_evaluated() is True
    assert qa.moyenne() == pytest.approx(6.0)
    assert list(qa.to_scores_dict()) == [
        "score_pertinence",
        "score_clarte",
        "score_coherence",
        "score_maitrise_technique",
        "score_soft_skills",
        "score_argumentation",
    ]


def test_question_evaluation_moyenne_sans_scores() -> None:
    qa = QuestionEvaluation("Q", "R", rag_context=RagContext(question="Q"))
    assert qa.moyenne() == 0.0


@pytest.mark.parametrize(
    ("moyenne", "attendu"),
    [(8.0, "A recruter"), (7.0, "A recruter"), (6.9, "Revoir"), (4.0, "Revoir"), (3.9, "Rejeter")],
)
def test_compute_recommandation_fallback(moyenne: float, attendu: str) -> None:
    assert _compute_recommandation_fallback(moyenne) == attendu


@pytest.mark.parametrize(
    ("brut", "moyenne", "attendu"),
    [
        ("A recruter", 8.0, "A recruter"),
        ("RECRUTER", 8.0, "A recruter"),
        ("à recruter", 8.0, "A recruter"),
        ("Revoir", 5.0, "Revoir"),
        ("à revoir", 5.0, "Revoir"),
        ("Rejeter", 2.0, "Rejeter"),
        ("Ne pas recruter", 8.0, "Rejeter"),
        ("", 5.0, "Revoir"),                      # vide → fallback
        ("proposition exotique", 1.0, "Rejeter"),  # inconnu → fallback
    ],
)
def test_normalize_recommandation(brut: str, moyenne: float, attendu: str) -> None:
    assert _normalize_recommandation(brut, moyenne) == attendu


def test_evaluation_report_compute_averages() -> None:
    report = EvaluationReport()
    report.evaluations = [
        _evaluated("Q1", base=8.0),
        _evaluated("Q2", base=6.0),
        QuestionEvaluation("Q3", "R", rag_context=RagContext(question="Q3")),  # non évaluée → exclue
    ]
    report.compute_averages()
    assert report.moyenne_pertinence == pytest.approx(7.0)
    assert report.moyenne_clarte == pytest.approx(7.0)
    assert report.moyenne_coherence == pytest.approx(7.0)
    assert report.moyenne_maitrise_technique == pytest.approx(7.0)
    assert report.moyenne_soft_skills == pytest.approx(7.0)
    assert report.moyenne_argumentation == pytest.approx(7.0)
    assert report.moyenne_generale == pytest.approx(7.0)


def test_evaluation_report_compute_averages_sans_evaluations() -> None:
    report = EvaluationReport()
    report.compute_averages()
    assert report.moyenne_generale == 0.0
    assert report.moyenne_pertinence == 0.0


def test_evaluation_report_to_persist_dict() -> None:
    report = EvaluationReport(candidat_email="a@b.c", candidat_nom="A")
    report.evaluations = [_evaluated(base=8.0)]
    report.compute_averages()
    report.synthese_globale = "Excellent profil."
    report.recommandation = "A recruter"

    persist = report.to_persist_dict("transcription complète")
    assert persist["id"]
    assert persist["moyenne_generale"] == pytest.approx(8.0)
    assert persist["decision"] == "A recruter"
    assert persist["commentaires_ia"] == "Excellent profil."
    assert persist["transcription_complete"] == "transcription complète"
    assert len(persist["evaluations_detail"]) == 1
    detail = persist["evaluations_detail"][0]
    assert detail["question"] == "Quelle est votre expérience ?"
    assert detail["scores"]["score_pertinence"] == 8.0


# ---------------------------------------------------------------------------
# Parsing LLM (prompts.py)
# ---------------------------------------------------------------------------


def test_extract_json_object_simple() -> None:
    from app.agents.evaluation.prompts import _extract_json_object

    assert _extract_json_object('Voici {"a": 1} la fin') == '{"a": 1}'
    assert _extract_json_object('{"deep": {"a": 1}}') == '{"deep": {"a": 1}}'


def test_extract_json_object_aucun_json() -> None:
    from app.agents.evaluation.prompts import _extract_json_object

    with pytest.raises(ValueError):
        _extract_json_object("aucun objet ici")


def test_extract_score_bornes() -> None:
    from app.agents.evaluation.prompts import _extract_score

    assert _extract_score(7.5) == 7.5
    assert _extract_score("8.0") == 8.0
    assert _extract_score(25.0) == 10.0          # borné haut
    assert _extract_score(-3.0) == 0.0           # borné bas
    assert _extract_score("abc") is None
    assert _extract_score(None) is None


def test_build_evaluation_prompt_avec_few_shot() -> None:
    from app.agents.evaluation.prompts import _build_evaluation_prompt
    from app.services.rag.types import BenchmarkCase

    rag = RagContext(
        question="Q",
        similar_cases=[
            BenchmarkCase(id="b1", question="Q", reference_answer="Référence", scores={}, justification="J")
        ],
    )
    prompt = _build_evaluation_prompt("Question ?", "Réponse du candidat", rag)
    assert "=== QUESTION POSÉE ===" in prompt
    assert "Question ?" in prompt
    assert "=== RÉPONSE DU CANDIDAT ===" in prompt
    assert "Réponse du candidat" in prompt
    assert "CAS ÉTALONNÉ" in prompt


def test_build_evaluation_prompt_sans_contexte() -> None:
    from app.agents.evaluation.prompts import _build_evaluation_prompt

    prompt = _build_evaluation_prompt("Q", "R", RagContext(question="Q"))
    assert "CAS ÉTALONNÉ" not in prompt
    assert "Évalue maintenant la réponse" in prompt


# ---------------------------------------------------------------------------
# Flux complet evaluate_interview (mocks LLM + MongoDB)
# ---------------------------------------------------------------------------


class _FakeLLM:
    """LLM factice : renvoie un JSON d'évaluation valide."""

    async def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        return (
            """{"score_pertinence": 8.0, "score_clarte": 7.5, "score_coherence": 8.0, """
            """"score_maitrise_technique": 8.5, "score_soft_skills": 7.0, "score_argumentation": 8.0, """
            """"commentaire": "Bon", "forces": ["Clair"], "faiblesses": ["Court"]}"""
        )


class _FakeSyntheseLLM:
    async def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        return (
            """{"synthese_globale": "Bon profil", "forces_globales": ["X"], """
            """"faiblesses_globales": ["Y"], "recommandation": "A recruter", """
            """"recommandation_justification": "Moyenne élevée"}"""
        )


class _FakeDB:
    """Faux MongoDB : candidats.find_one + update_one en mémoire."""

    def __init__(self) -> None:
        self.updates: list[tuple[dict, dict]] = []

    class candidats:
        @staticmethod
        async def find_one(query: dict) -> None:
            return None

        @staticmethod
        async def update_one(*args, **kwargs) -> SimpleNamespace:
            return SimpleNamespace(upserted_id=None)


@pytest.mark.asyncio
async def test_evaluate_single_qa_succes(monkeypatch: pytest.MonkeyPatch, chroma_env) -> None:
    """Évalue une Q/R avec un LLM mocké ; les scores sont remplis et aucune erreur."""
    import app.agents.evaluation.prompts as prompts_mod

    monkeypatch.setattr(
        "app.services.eval_rag_service.build_rag_context_for_question",
        lambda question, top_k, answer: RagContext(question=question),
    )
    monkeypatch.setattr(prompts_mod, "build_evaluation_llm", lambda: _FakeLLM())

    result = await prompts_mod.evaluate_single_qa(
        question="Présentez-vous",
        reponse="Je suis data scientist.",
        rag_top_k=3,
    )
    assert result.is_evaluated() is True
    assert result.score_pertinence == 8.0
    assert result.score_argumentation == 8.0
    assert result.evaluation_error == ""
    assert result.forces == ["Clair"]


@pytest.mark.asyncio
async def test_evaluate_single_qa_erreur_llm(monkeypatch: pytest.MonkeyPatch, chroma_env) -> None:
    """Si le LLM échoue, l'évaluation est marquée en erreur sans crash."""
    import app.agents.evaluation.prompts as prompts_mod

    class _FailLLM:
        async def generate(self, *, system_prompt: str, user_prompt: str) -> str:
            raise RuntimeError("boom")

    monkeypatch.setattr(
        "app.services.eval_rag_service.build_rag_context_for_question",
        lambda question, top_k, answer: RagContext(question=question),
    )
    monkeypatch.setattr(prompts_mod, "build_evaluation_llm", lambda: _FailLLM())

    result = await prompts_mod.evaluate_single_qa("Q", "R", rag_top_k=3)
    assert result.is_evaluated() is False
    assert "boom" in result.evaluation_error


@pytest.mark.asyncio
async def test_generate_synthese_sans_evaluations() -> None:
    from app.agents.evaluation.prompts import generate_synthese

    result = await generate_synthese([])
    assert result["recommandation"] == "En attente"
    assert result["synthese_globale"] == "Aucune évaluation disponible."


@pytest.mark.asyncio
async def test_generate_synthese_avec_llm(monkeypatch: pytest.MonkeyPatch, chroma_env) -> None:
    import app.agents.evaluation.prompts as prompts_mod

    monkeypatch.setattr(prompts_mod, "build_evaluation_llm", lambda: _FakeSyntheseLLM())

    result = await prompts_mod.generate_synthese([_evaluated(base=8.0)])
    assert result["recommandation"] == "A recruter"
    assert result["synthese_globale"] == "Bon profil"
    assert result["forces_globales"] == ["X"]


@pytest.mark.asyncio
async def test_evaluate_interview_flux_complet(monkeypatch: pytest.MonkeyPatch, chroma_env) -> None:
    """
    Vérifie le flux complet de l'agent : extraction Q/R → évaluation → synthèse
    → persistance MongoDB, en mockant LLM, ChromaDB et MongoDB.
    """
    import app.agents.evaluation.prompts as prompts_mod
    from app.agents.evaluation import service as service_mod
    from app.agents.evaluation.service import evaluate_interview

    async def fake_resolve(identity: str) -> dict | None:
        return {"_id": "obj1", "email": "candidat@example.com", "nom": "Candidat"}

    fake_db = _FakeDB()

    monkeypatch.setattr(service_mod, "resolve_candidat_doc", fake_resolve)
    monkeypatch.setattr(service_mod, "get_database", lambda: fake_db)
    monkeypatch.setattr(
        "app.services.eval_rag_service.ensure_benchmarks_indexed", lambda: True,
    )
    monkeypatch.setattr(
        "app.services.eval_rag_service.extract_qa_pairs",
        lambda transcript: [{"question": "Parlez-moi de vous", "reponse": "Data scientist 5 ans"}],
    )
    async def _fake_single_qa(question, reponse, rag_top_k):
        return _evaluated(question=question)

    monkeypatch.setattr(service_mod, "evaluate_single_qa", _fake_single_qa)
    monkeypatch.setattr(prompts_mod, "build_evaluation_llm", lambda: _FakeSyntheseLLM())

    eval_id = await evaluate_interview(
        transcript="AGENT: Parlez-moi de vous\nCANDIDAT: Data scientist 5 ans",
        participant_identity="candidat@example.com",
    )
    assert eval_id is not None
    assert fake_db.updates == []  # update_one mocké, aucune écriture réseau


@pytest.mark.asyncio
async def test_evaluate_interview_garde_resevaluation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Un candidat déjà évalué (decision_status=EVALUATED) est ignoré."""
    import app.agents.evaluation.prompts as prompts_mod
    from app.agents.evaluation import service as service_mod
    from app.agents.evaluation.service import evaluate_interview

    async def fake_resolve(identity: str) -> dict | None:
        return {"decision_status": "EVALUATED", "evaluation_status": None}

    assert_called = False

    def fake_ensure() -> bool:
        nonlocal assert_called
        assert_called = True
        return True

    monkeypatch.setattr(service_mod, "resolve_candidat_doc", fake_resolve)
    monkeypatch.setattr("app.services.eval_rag_service.ensure_benchmarks_indexed", fake_ensure)

    eval_id = await evaluate_interview(
        transcript="AGENT: Q\nCANDIDAT: R",
        participant_identity="candidat@example.com",
    )
    assert eval_id is None
    assert assert_called is False  # on ne va pas plus loin que la garde


@pytest.mark.asyncio
async def test_evaluate_interview_identity_hexlike_non_resolue(monkeypatch: pytest.MonkeyPatch) -> None:
    """Une identité hexadécimale irrésolvable ne crée pas de candidat fantôme."""
    from app.agents.evaluation import service as service_mod
    from app.agents.evaluation.service import evaluate_interview

    async def fake_resolve(identity: str) -> None:
        return None

    monkeypatch.setattr(service_mod, "resolve_candidat_doc", fake_resolve)
    monkeypatch.setattr(
        "app.services.eval_rag_service.ensure_benchmarks_indexed", lambda: True,
    )
    monkeypatch.setattr(
        "app.services.eval_rag_service.extract_qa_pairs",
        lambda transcript: [{"question": "Q", "reponse": "R"}],
    )
    async def _fake_single_qa(question, reponse, rag_top_k):
        return _evaluated(question=question)

    monkeypatch.setattr(service_mod, "evaluate_single_qa", _fake_single_qa)

    eval_id = await evaluate_interview(
        transcript="AGENT: Q\nCANDIDAT: R",
        participant_identity="a1b2c3d4e5f6",
    )
    assert eval_id is None


def test_evaluate_interview_background_backgroundtasks(monkeypatch: pytest.MonkeyPatch) -> None:
    """evaluate_interview_background installe la tâche dans BackgroundTasks."""
    from app.agents.evaluation.service import evaluate_interview_background

    captured: list[tuple] = []

    class _Bg:
        def add_task(self, func, **kwargs) -> None:
            captured.append((func, kwargs))

    evaluate_interview_background(
        transcript="T",
        participant_identity="x@y.z",
        background_tasks=_Bg(),
    )
    assert len(captured) == 1
    func, kwargs = captured[0]
    assert kwargs == {"transcript": "T", "participant_identity": "x@y.z"}
    assert func.__name__ == "evaluate_interview"


# ---------------------------------------------------------------------------
# compatibilité du module canonique
# ---------------------------------------------------------------------------


def test_evaluation_agent_reexports_publiques() -> None:
    import app.agents.evaluation_agent as canon

    for symbol in [
        "EvaluationReport",
        "QuestionEvaluation",
        "RAG_TOP_K",
        "SYNTHESE_PROMPT",
        "SYSTEM_PROMPT",
        "evaluate_interview",
        "evaluate_interview_background",
        "evaluate_single_qa",
        "generate_synthese",
        "resolve_candidat_doc",
    ]:
        assert hasattr(canon, symbol), f"symbole manquant: {symbol}"
    assert canon.RAG_TOP_K >= 1

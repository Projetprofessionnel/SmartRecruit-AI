"""
Tests des agents de sourcing (app/agents/sourcing_agent.py) et de matching
(app/agents/matching_agent.py, app/agents/matching/*).

Couvre :
- l'API publique du module canonique de matching ;
- le score hybride (vectoriel + compétences) et ses constantes ;
- l'embedding (via le faux déterministe) et la similarité cosinus ;
- l'extraction et le scoring des compétences ;
- la construction des profils (CV et JD) ;
- le flux complet upsert ChromaDB → match_job_description ;
- l'agent de sourcing : extraction heuristique et fonction publique.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.agents import matching_agent
from app.agents.matching_agent import (
    SHORTLIST_THRESHOLD,
    WEIGHT_SKILLS,
    WEIGHT_VECTOR,
    build_jd_profile_from_text,
    build_job_matching_profile,
    build_matching_profile,
    calculate_matching_score,
    compute_cosine_similarity,
    compute_matching_score_direct,
    compute_skills_score,
    extract_skills_from_jd_text,
    match_job_description,
    upsert_cv_embedding,
)
from app.agents.sourcing_agent import (
    StructuredCV,
    _fallback_extract_from_text,
    _normalize_text,
    extract_structured_cv_from_text,
    extract_text_from_pdf,
)


# ---------------------------------------------------------------------------
# Agent de sourcing : API publique (refactorisation)
# ---------------------------------------------------------------------------


def test_sourcing_agent_reexports_publiques() -> None:
    """Le module canonique doit réexporter tous les symboles de l'API publique."""
    import app.agents.sourcing_agent as canon

    for symbol in [
        "CVDataSchema",
        "ExperienceItem",
        "GEMINI_EXTRACTION_PROMPT",
        "GEMINI_TEXT_EXTRACTION_PROMPT",
        "LangueItem",
        "StructuredCV",
        "_extract_cv_via_gemini_structured",
        "_extract_with_pdfminer",
        "_extract_with_pymupdf",
        "_fallback_extract_from_text",
        "_gemini_data_to_structured",
        "_normalize_text",
        "extract_structured_cv_from_text",
        "extract_text_from_pdf",
        "process_pdf_cv",
    ]:
        assert hasattr(canon, symbol), f"symbole manquant: {symbol}"


def test_sourcing_package_reexports_paquets() -> None:
    """Le paquet app.agents.sourcing expose les mêmes symboles que le canonique."""
    import app.agents.sourcing as package

    assert package.StructuredCV is StructuredCV
    assert package._fallback_extract_from_text is _fallback_extract_from_text
    assert package._normalize_text is _normalize_text
    assert package.extract_text_from_pdf is extract_text_from_pdf
    assert package.extract_structured_cv_from_text is extract_structured_cv_from_text


# ---------------------------------------------------------------------------
# Agent de matching : API publique (refactorisation)
# ---------------------------------------------------------------------------


def test_matching_agent_reexports_publiques() -> None:
    """Le module canonique doit réexporter tous les symboles de l'API publique."""
    for symbol in [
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
    ]:
        assert hasattr(matching_agent, symbol), f"symbole manquant: {symbol}"
    assert matching_agent.match_cv_with_jd is matching_agent.match_job_description


# ---------------------------------------------------------------------------
# Score hybride
# ---------------------------------------------------------------------------


def test_calculate_matching_score_borne() -> None:
    score = calculate_matching_score(raw_cosine=2.0, candidate_skills=[], required_skills=[])
    assert 0.0 <= score <= 1.0
    # vectoriel borné à 1.0 ; skills=0.0 → WEIGHT_VECTOR * 1.0 + WEIGHT_SKILLS * 0.0
    assert score == pytest.approx(WEIGHT_VECTOR)


def test_calculate_matching_score_mix() -> None:
    # cosinus=1.0 → weight vectoriel ; compétences 1/2 → skills=0.5
    score = calculate_matching_score(
        raw_cosine=1.0,
        candidate_skills=["python", "autre"],
        required_skills=["python", "sql"],
    )
    assert score == pytest.approx(WEIGHT_VECTOR + WEIGHT_SKILLS * 0.5)


def test_calculate_matching_score_invalide() -> None:
    score = calculate_matching_score(raw_cosine="abc", candidate_skills=[], required_skills=[])  # type: ignore[arg-type]
    assert score == 0.0


def test_calculate_matching_score_erreur_comp() -> None:
    # candidate_skills non-itérable → compute_skills_score gère le cas
    score = calculate_matching_score(raw_cosine=0.5, candidate_skills=None, required_skills=["python"])  # type: ignore[arg-type]
    assert 0.0 <= score <= 1.0


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------


def test_compute_cosine_similarity_textes_identiques() -> None:
    assert compute_cosine_similarity("data scientist python", "data scientist python") == pytest.approx(1.0, abs=1e-3)


def test_compute_cosine_similarity_textes_differents() -> None:
    sim = compute_cosine_similarity("python sql pandas", "coiffure cuisine")
    assert sim < 0.5


def test_compute_cosine_similarity_vide() -> None:
    assert compute_cosine_similarity("", "texte") == 0.0
    assert compute_cosine_similarity("texte", "") == 0.0


def test_build_embedding_dimension() -> None:
    from app.agents.matching.embeddings import build_embedding

    vec = build_embedding("un texte quelconque")
    assert isinstance(vec, np.ndarray)
    assert vec.ndim == 1
    assert vec.shape == (384,)
    assert vec.dtype == np.float32


# ---------------------------------------------------------------------------
# Compétences : extraction + scoring
# ---------------------------------------------------------------------------


def test_extract_skills_from_jd_text_section() -> None:
    jd = (
        "Chef de projet data\n"
        "Compétences :\n"
        "- Python\n"
        "- SQL\n"
        "- Machine Learning\n"
    )
    skills = extract_skills_from_jd_text(jd)
    assert "Python" in skills
    assert "SQL" in skills
    assert "Machine Learning" in skills


def test_extract_skills_fallback_mots_cles() -> None:
    from app.agents.matching_agent import extract_skills_keyword_fallback

    skills = extract_skills_keyword_fallback("Nous cherchons un expert Python et SQL.")
    assert "python" in skills
    assert "sql" in skills


def test_extract_skills_fallback_vide() -> None:
    from app.agents.matching_agent import extract_skills_keyword_fallback

    assert extract_skills_keyword_fallback("") == []
    assert extract_skills_keyword_fallback(None) == []  # type: ignore[arg-type]


def test_compute_skills_score_precision() -> None:
    # Précision = intersection / requises = 2/3, pas Jaccard (2/4)
    score = compute_skills_score(
        candidate_skills=["python", "sql", "pandas", "excel"],
        required_skills=["python", "sql", "numpy"],
    )
    assert score == pytest.approx(round(2 / 3, 4))  # arrondi 4 décimales


def test_compute_skills_score_cas_limites() -> None:
    assert compute_skills_score([], ["python"]) == 0.0
    assert compute_skills_score(["python"], []) == 0.0
    assert compute_skills_score(["python"], ["python", "openai"]) == 0.5
    assert compute_skills_score(None, ["python"]) == 0.0  # type: ignore[arg-type]


def test_compute_skills_score_normalise() -> None:
    assert compute_skills_score(["Python (avancé)"], ["python"]) == 1.0


# ---------------------------------------------------------------------------
# Profils
# ---------------------------------------------------------------------------


def test_build_matching_profile() -> None:
    candidat = {
        "profil": "Data Scientist",
        "competences": ["python", "sql"],
        "diplomes": ["Master Data Science"],
        "experiences": [
            {"poste": "Data Scientist", "description": "Modélisation", "entreprise": "ACME"},
        ],
    }
    profile = build_matching_profile(candidat)
    assert "Profil: Data Scientist" in profile
    assert "Compétences clés: python, sql" in profile
    assert "Data Scientist" in profile
    assert "ACME" in profile


def test_build_job_matching_profile() -> None:
    jd = {
        "titre": "Data Engineer",
        "missions": ["Construire des pipelines", "Optimiser les coûts"],
        "competences_requises": ["python", "spark"],
        "profil_recherche": "Autonome",
    }
    profile = build_job_matching_profile(jd)
    assert "Poste: Data Engineer" in profile
    assert "Construire des pipelines" in profile
    assert "Compétences requises: python, spark" in profile


def test_build_jd_profile_from_text_structure() -> None:
    jd_text = (
        "Data Engineer\n"
        "Missions :\n"
        "- Construire des pipelines ETL\n"
        "Compétences requises :\n"
        "- Python\n"
        "- Spark\n"
    )
    profile = build_jd_profile_from_text(jd_text)
    assert "Poste: Data Engineer" in profile
    assert "Missions:" in profile
    assert "Compétences clés:" in profile


# ---------------------------------------------------------------------------
# Flux ChromaDB : upsert + match
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_match_job_description_upsert_puis_match(chroma_env, no_mongo) -> None:
    """Upsert de deux CV puis matching : le candidat aux compétences alignées
    sur la JD doit sortir en premier."""
    cv1 = (
        "Data Scientist senior spécialisé Python, SQL, Machine Learning, "
        "Deep Learning, PyTorch. 5 ans d'expérience en modélisation."
    )
    cv2 = (
        "Gérant de restaurant, cuisine italienne, gestion d'équipe, "
        "chiffre d'affaires, plats typiques."
    )
    jd = (
        "Data Scientist : Python, SQL, Machine Learning, Deep Learning, "
        "statistiques, modélisation."
    )

    await upsert_cv_embedding(cv_text=cv1, nom="DS", email="ds@ex.com", competences=["python", "sql", "machine learning"])
    await upsert_cv_embedding(cv_text=cv2, nom="Chef", email="chef@ex.com", competences=["cuisine", "gestion"])

    matches = await match_job_description(jd, top_k=2)

    assert len(matches) == 2
    assert matches[0].email == "ds@ex.com"
    assert matches[0].score_cosinus >= matches[1].score_cosinus
    assert matches[0].score_cosinus >= SHORTLIST_THRESHOLD
    assert 0.0 <= matches[0].score_vectoriel <= 1.0
    assert 0.0 <= matches[0].score_skills <= 1.0


@pytest.mark.asyncio
async def test_match_job_description_jd_vide(chroma_env, no_mongo) -> None:
    await upsert_cv_embedding(cv_text="un CV quelconque")
    with pytest.raises(ValueError):
        await match_job_description("   ")


@pytest.mark.asyncio
async def test_upsert_cv_embedding_textes_vides(chroma_env) -> None:
    with pytest.raises(ValueError):
        await upsert_cv_embedding(cv_text="", matching_text="")


@pytest.mark.asyncio
async def test_upsert_puis_match_sans_enrichissement_mongo(chroma_env, no_mongo) -> None:
    """Sans MongoDB, les métadonnées ChromaDB sont utilisées telles quelles."""
    await upsert_cv_embedding(
        cv_text="Un CV data python sql",
        nom="Alain",
        email="alain@ex.com",
        competences=["python", "sql"],
    )
    matches = await match_job_description("Profil data python sql", top_k=1)
    assert len(matches) == 1
    assert matches[0].nom == "Alain"
    assert matches[0].email == "alain@ex.com"


# ---------------------------------------------------------------------------
# Matching direct (compute_matching_score_direct)
# ---------------------------------------------------------------------------


def test_compute_matching_score_direct_sans_jd() -> None:
    candidat = {"competences": ["python", "sql"]}
    score = compute_matching_score_direct(candidat, jd_competences=["python", "sql"])
    # sans jd_text : profils vides → cosinus=0, skills=1.0 → WEIGHT_SKILLS*1.0
    assert score == pytest.approx(WEIGHT_SKILLS, abs=1e-3)


def test_compute_matching_score_direct_avec_jd() -> None:
    candidat = {"competences": ["python", "sql"], "profil": "Data Scientist"}
    jd_texte = '{"titre": "Data Scientist", "competences_requises": ["python", "sql", "pandas"]}'
    score = compute_matching_score_direct(candidat, jd_competences=["python", "sql", "pandas"], jd_text=jd_texte)
    assert 0.0 <= score <= 1.0


# ---------------------------------------------------------------------------
# Agent de sourcing
# ---------------------------------------------------------------------------


def test_fallback_extrait_nom_email_competences() -> None:
    cv = """JEAN MARC
    Data Scientist senior
    Contact : jean.marc@example.com
    Compétences : Python, SQL, Machine Learning
    Expérience professionnelle :
    - Data Scientist chez ACME (2020-2024)
    """
    parsed = _fallback_extract_from_text(cv)
    assert parsed.nom == "JEAN MARC"
    assert parsed.email == "jean.marc@example.com"
    assert "Python" in parsed.competences
    assert "SQL" in parsed.competences
    assert "Machine Learning" in parsed.competences
    assert any("ACME" in exp for exp in parsed.experiences)


def test_fallback_extrait_cv_sans_competences() -> None:
    parsed = _fallback_extract_from_text("Nom simple\nPas de section compétences ici")
    assert parsed.nom == "Nom simple"
    assert parsed.competences == []


def test_gemini_data_to_structured() -> None:
    from app.agents.sourcing_agent import _gemini_data_to_structured

    data = {
        "nom": "Alice",
        "email": "alice@ex.com",
        "telephone": "+237600000000",
        "localisation": "Douala",
        "profil": "Data Analyst",
        "experience_years": 3,
        "competences": ["excel", "sql"],
        "diplomes": ["Licence Info"],
        "certifications": ["Google"],
        "langues": [{"langue": "Français", "niveau": "Courant"}],
        "centres_interet": ["Lecture"],
        "experiences": [
            {"poste": "Analyste", "entreprise": "ACME", "duree": "2022", "description": "Reporting"}
        ],
    }
    structured = _gemini_data_to_structured(data)
    assert structured.nom == "Alice"
    assert structured.email == "alice@ex.com"
    assert structured.experience_years == 3
    assert structured.langues == [{"langue": "Français", "niveau": "Courant"}]
    assert any("ACME" in exp for exp in structured.experiences)
    assert structured.experiences[0].startswith("Poste :")


@pytest.mark.asyncio
async def test_extract_structured_cv_sans_cle_api(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sans GOOGLE_API_KEY, le fallback heuristique est utilisé (teste la
    fonction publique asynchrone et le chemin sans Gemini)."""
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    cv = "MARIE CURIE\nEmail : marie@ex.com\nCompétences : Python, SQL\n"
    structured = await extract_structured_cv_from_text(cv)
    assert structured.nom == "MARIE CURIE"
    assert structured.email == "marie@ex.com"


@pytest.mark.asyncio
async def test_extract_structured_cv_texte_vide() -> None:
    structured = await extract_structured_cv_from_text("   ")
    assert structured.nom is None
    assert structured.competences == []


def test_extract_text_from_pdf_fichier_inexistant() -> None:
    assert extract_text_from_pdf(Path("/fichier/inexistant.pdf")) == ""


def test_extract_text_from_pdf_valid(tmp_path: Path) -> None:
    """PDF éphémère valide : PyMuPDF doit extraire son texte."""
    from reportlab.pdfgen import canvas

    pdf_path = tmp_path / "mini.pdf"
    c = canvas.Canvas(str(pdf_path))
    c.drawString(72, 720, "Je suis un CV de test avec Python et SQL")
    c.save()

    text = extract_text_from_pdf(pdf_path)
    assert "Python" in text
    assert "SQL" in text


def test_normalize_text() -> None:
    # normalize_text réduit les espaces multiples mais conserve ceux placés
    # en fin de ligne avant un retour à la ligne.
    assert _normalize_text("  a   b  \n\n\n c ") == "a b \n\n c"


# ---------------------------------------------------------------------------
# Pipeline sourcing + matching (application.sourcing_matching.pipeline)
# ---------------------------------------------------------------------------


class _FakeUpsertDB:
    """Mini-faux MongoDB pour le pipeline : candidats.insert_one / update_one,
    shortlists.delete_many / insert_many, le tout en mémoire."""

    def __init__(self) -> None:
        self.candidats = _FakeCandidatsCollection()
        self.shortlists = _FakeShortlistsCollection()


class _FakeCandidatsCollection:
    def __init__(self) -> None:
        self.docs: dict[str, dict] = {}

    async def find_one(self, query: dict) -> dict | None:
        email = query.get("email")
        if email:
            return self.docs.get(email)
        return None

    async def insert_one(self, doc: dict) -> SimpleNamespace:
        oid = "id-" + doc["email"]
        self.docs[doc["email"]] = {**doc, "_id": oid}
        return SimpleNamespace(inserted_id=oid)

    async def update_one(self, filter_: dict, update: dict) -> None:
        email = filter_.get("email")
        if email and email in self.docs:
            self.docs[email].update(update.get("$set", {}))


class _FakeShortlistsCollection:
    def __init__(self) -> None:
        self.docs: list[dict] = []

    async def delete_many(self, query: dict) -> None:
        self.docs = [d for d in self.docs if d.get("jd_key") != query.get("jd_key")]

    async def insert_many(self, docs: list[dict]) -> None:
        self.docs.extend(docs)


@pytest.mark.asyncio
async def test_pipeline_sourcing_matching(
    monkeypatch: pytest.MonkeyPatch,
    chroma_env,
) -> None:
    """Le pipeline complet : extraction CV → upsert MongoDB → upsert ChromaDB
    → matching → shortlist. Avec DEUX CV upsertés, celui aligné sur la JD
    sort premier en court-circuitant Gemini."""
    import app.application.sourcing_matching.pipeline as pipeline_mod
    from app.application.sourcing_matching.pipeline import (
        run_sourcing_and_semantic_matching_pipeline,
    )
    from app.agents.sourcing_agent import StructuredCV

    fake_db = _FakeUpsertDB()
    monkeypatch.setattr(pipeline_mod, "get_database", lambda: fake_db)

    async def _fake_extract(cv_text: str) -> StructuredCV:
        if "Marie" in cv_text:
            return StructuredCV(
                nom="Marie Curie", email="marie@ex.com",
                competences=["python", "sql", "machine learning"],
                experience_years=4, profil="Data Scientist",
            )
        return StructuredCV(
            nom="Paul Chef", email="paul@ex.com",
            competences=["cuisine", "gestion"],
            experience_years=10, profil="Chef cuisinier",
        )

    monkeypatch.setattr(pipeline_mod, "extract_structured_cv_from_text", _fake_extract)
    monkeypatch.setattr(
        "app.agents.sourcing_agent.extract_structured_cv_from_text", _fake_extract,
    )

    # Pre-upsert: le chef pour qu'il soit dans ChromaDB aussi
    await upsert_cv_embedding(
        cv_text="Paul chef cuisine gestion",
        matching_text="Chef cuisinier : cuisine, gestion",
        nom="Paul Chef", email="paul@ex.com",
        competences=["cuisine", "gestion"],
    )

    cv_marie = (
        "Marie Curie, Data Scientist senior. Compétences : Python, SQL, "
        "Machine Learning, statistiques. 4 ans d'expérience en modélisation."
    )
    jd = (
        "Data Scientist : Python, SQL, Machine Learning, statistiques. "
        "Modélisation prédictive."
    )

    results = await run_sourcing_and_semantic_matching_pipeline(
        cv_text=cv_marie,
        jd_text=jd,
        candidate_cv_url="https://ex.com/marie.pdf",
    )

    assert len(results) >= 1
    assert results[0].email == "marie@ex.com"
    # MongoDB : le candidat Marie a été créé
    assert "marie@ex.com" in fake_db.candidats.docs
    assert fake_db.candidats.docs["marie@ex.com"]["cv_url"] == "https://ex.com/marie.pdf"
    # Shortlist persistée
    assert len(fake_db.shortlists.docs) >= 1


@pytest.mark.asyncio
async def test_pipeline_vide_erreur() -> None:
    from app.application.sourcing_matching.pipeline import (
        run_sourcing_and_semantic_matching_pipeline,
    )

    with pytest.raises(ValueError):
        await run_sourcing_and_semantic_matching_pipeline(cv_text="", jd_text="JD")
    with pytest.raises(ValueError):
        await run_sourcing_and_semantic_matching_pipeline(cv_text="CV", jd_text="  ")

"""
Tests de robustesse du générateur de rapport PDF (app.utils.pdf).

Historique : les textes LLM contenant des chevrons non fermés (ex. "score <
50", "<<motif>>") provoquaient l'erreur ReportLab :

    paraparser: syntax error: parse ended with 1 unclosed tags

Le paraparser de ReportLab interprète ``<``, ``>``, ``&`` comme du balisage.
``_sanitize_text`` échappe désormais ces caractères avant la construction
des Paragraphs. Ces tests verrouillent la régression.
"""

from __future__ import annotations

import pytest

from app.utils.pdf.styles import _sanitize_text


def _report_payload_piege() -> dict:
    """
    Payload de rapport minimal couvrant toutes les sections du PDF, avec des
    valeurs contenant du pseudo-balisage / chevrons non fermés (sortie LLM).
    """
    return {
        "candidat_id": "000000000000000000000000",
        "nom": "Candidat <Test>",
        "email": "test&example@x.com",
        "competences": ["python", "sql"],
        "decision_status": "EVALUATED",
        "matching_score": 0.85,
        "livekit_room": None,
        "evaluation": {
            "score_pertinence": 0.8,
            "score_clarte": 0.75,
            "score_coherence": 0.82,
            "score_maitrise_technique": 0.78,
            "score_soft_skills": 0.7,
            "score_argumentation": 0.76,
            "moyenne_generale": 0.77,
            "forces": ["Force <importante>", "Rigueur & soin"],
            "faiblesses": ["Faiblesse <<critique>>"],
            "synthese": "Le score est < 50% et la condition vérifie a < b <<c>>.",
            "decision": "À revoir",
            "decision_justification": "Écart > 2 points ; voir x & y.",
            "evaluations_detail": [
                {
                    "question": "Avez-vous plus de <3 ans d'expérience ?",
                    "reponse": "J'ai <2 ans, mais je compense >> le manque.",
                    "scores": {"score_pertinence": 0.8},
                    "commentaire": "Commentaire & analyse <ok>.",
                    "forces": ["Clarté"],
                    "faiblesses": [],
                }
            ],
            "date_entretien": "2026-08-20 10:00:00",
        },
        "generated_at": "2026-08-20T22:00:00.000Z",
    }


def test_sanitize_text_echappe_balisage() -> None:
    """
    Les chevrons bruts sont remplacés par des entités (les suites "<<" / ">>"
    qui faisaient planter le paraparser ne doivent plus survivre).
    """
    result = _sanitize_text("a < b & c > d")
    assert "<" not in result
    assert ">" not in result

    # Aucune séquence ambiguë survivante pour le paraparser.
    assert "<<" not in result
    assert ">>" not in result

    # Le résultat est un balisage valide : paraparser + rendu OK.
    _build_and_check_paragraph(result)


def _build_and_check_paragraph(text: str) -> None:
    """Vérifie que le texte passe sans erreur dans un Paragraph ReportLab."""
    from reportlab.platypus import Paragraph

    from app.utils.pdf.styles import build_styles

    _, _, body_style, _ = build_styles()
    # La construction du Paragraph déclenche le paraparser : une erreur de
    # balisage (tags non fermés) lèverait ici une exception.
    Paragraph(text, body_style)


def test_sanitize_text_conserve_accents_winansi() -> None:
    """
    Les caractères WinAnsi (accents français, tiret cadratin — encodable en
    cp1252) restent intacts : seule la neutralisation du balisage s'applique.
    """
    result = _sanitize_text("évaluation à revoir — très bien")
    assert "évaluation à revoir — très bien" in result
    assert "<" not in result


def test_sanitize_text_remplace_non_winansi() -> None:
    """Un caractère hors WinAnsi (émoji) est remplacé, pas d'exception."""
    result = _sanitize_text("Profil excellent 😀")
    assert "😀" not in result


def test_generation_pdf_avec_textes_pieges() -> None:
    """
    La génération du PDF ne doit pas lever d'erreur paraparser malgré les
    chevrons non fermés dans les textes LLM (bug historique).
    """
    from app.utils.pdf_generator import generate_candidate_pdf_report

    pdf_bytes = generate_candidate_pdf_report(_report_payload_piege())

    # Signature PDF attendue (même si le document est vide, la signature existe).
    assert pdf_bytes[:4] == b"%PDF"
    assert pdf_bytes.rstrip().endswith(b"%%EOF")
    assert len(pdf_bytes) > 1000


@pytest.mark.parametrize(
    "champ",
    [
        "synthese",
        "decision_justification",
        "date_entretien",
    ],
)
def test_generation_pdf_texte_malveillant_par_champ(champ: str) -> None:
    """
    Chaque champ texte testé individuellement avec du balisage brisé
    (exactement le motif de l'erreur signalée : un tag ouvrant non fermé).
    """
    from app.utils.pdf_generator import generate_candidate_pdf_report

    payload = _report_payload_piege()
    if champ == "date_entretien":
        payload["evaluation"][champ] = "2026-08-20 <<non fermé"
    else:
        payload["evaluation"][champ] = "texte avec <b et <i non fermés"

    pdf_bytes = generate_candidate_pdf_report(payload)
    assert pdf_bytes[:4] == b"%PDF"

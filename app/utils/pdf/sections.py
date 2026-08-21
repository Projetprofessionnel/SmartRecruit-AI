"""
Construction des sections du rapport PDF d'évaluation candidat.

Extraits de l'ancien ``app/utils/pdf_generator.py`` : les blocs ReportLab
(Platypus) — en-tête, synthèse, tableau des notes, forces/faiblesses et
détail question par question — sont construits ici et assemblés par
``app.utils.pdf_generator.generate_candidate_pdf_report``.
"""

from __future__ import annotations

from typing import Any

from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.platypus import HRFlowable, KeepTogether, Paragraph, Spacer, Table, TableStyle

from app.utils.pdf.styles import (
    AMBER_ACCENT,
    BG_LIGHT,
    FAIBLESSES_BG,
    FORCES_BG,
    GREEN_ACCENT,
    PRIMARY_COLOR,
    RED_ACCENT,
    _sanitize_text,
)


def build_header(
    report_json: dict[str, Any],
    *,
    title_style: Any,
    body_style: Any,
) -> list[Any]:
    """
    Construit l'en-tête du rapport : titre + tableau des métadonnées.

    Returns:
        Liste de flowables (titre, spacer, meta_table, spacer).
    """
    eval_data = report_json.get("evaluation", {}) or {}
    decision = _sanitize_text(eval_data.get("decision", "N/A")).strip() or "N/A"

    # Couleur de la décision selon la recommandation métier :
    #   "Rejeter"/"Rejeté" → rouge ; "Revoir" → orange ; sinon → vert
    decision_lower = decision.lower()
    if any(token in decision_lower for token in ("rejet", "reject")):
        decision_color = RED_ACCENT
    elif "revoir" in decision_lower:
        decision_color = AMBER_ACCENT
    else:
        decision_color = GREEN_ACCENT

    # Valeurs sûres
    nom = _sanitize_text(report_json.get("nom", "N/A")) or "N/A"
    email = _sanitize_text(report_json.get("email", "N/A")) or "N/A"
    matching_score = report_json.get("matching_score", 0.0) or 0.0
    try:
        matching_pct = int(float(matching_score) * 100)
    except (TypeError, ValueError):
        matching_pct = 0
    moyenne_generale = eval_data.get("moyenne_generale", 0)
    try:
        moyenne_generale_str = f"{float(moyenne_generale):.2f}".rstrip("0").rstrip(".")
    except (TypeError, ValueError):
        moyenne_generale_str = "N/A"
    date_entretien = _sanitize_text(eval_data.get("date_entretien", "")) or "N/A"
    date_entretien_short = date_entretien[:10] if len(date_entretien) >= 10 else date_entretien

    meta_data = [
        [
            Paragraph(f"<b>Candidat :</b> {nom}", body_style),
            Paragraph(f"<b>Email :</b> {email}", body_style),
        ],
        [
            Paragraph(f"<b>Score Matching CV :</b> {matching_pct}%", body_style),
            Paragraph(f"<b>Moyenne Entretien :</b> {moyenne_generale_str} / 10", body_style),
        ],
        [
            Paragraph(
                f"<b>Décision Finale :</b> <font color='{decision_color.hexval()}'><b>{decision.upper()}</b></font>",
                body_style,
            ),
            Paragraph(f"<b>Date :</b> {date_entretien_short}", body_style),
        ],
    ]

    meta_table = Table(meta_data, colWidths=[3.75 * inch, 3.75 * inch])
    meta_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), BG_LIGHT),
        ("PADDING", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LINEBELOW", (0, -1), (-1, -1), 1, PRIMARY_COLOR),
    ]))

    return [
        Paragraph("SmartRecrut AI — Rapport d'Évaluation", title_style),
        Spacer(1, 4),
        meta_table,
        Spacer(1, 10),
    ]


def build_synthese(
    eval_data: dict[str, Any],
    *,
    h2_style: Any,
    body_style: Any,
    bold_body: Any,
) -> list[Any]:
    """
    Construit la section synthèse + justification de la décision.

    Returns:
        Liste de flowables.
    """
    story: list[Any] = [
        Paragraph("Synthèse de l'Évaluation", h2_style),
    ]
    synthese = _sanitize_text(eval_data.get("synthese", "")) or "Aucune synthèse disponible."
    story.append(Paragraph(synthese, body_style))
    story.append(Spacer(1, 6))

    story.append(Paragraph("Justification de la Décision :", bold_body))
    justification = _sanitize_text(eval_data.get("decision_justification", "")) or "N/A"
    story.append(Paragraph(justification, body_style))
    story.append(Spacer(1, 10))
    return story


def build_scores_table(
    eval_data: dict[str, Any],
    *,
    h2_style: Any,
    bold_body: Any,
) -> list[Any]:
    """
    Construit le tableau des 6 notes détaillées (critère / note / critère / note).

    Returns:
        Liste de flowables.
    """
    story: list[Any] = [Paragraph("Détail des Notes Métriques", h2_style)]
    scores_headers = ["Critère", "Note / 10", "Critère", "Note / 10"]

    def _score_str(key: str) -> str:
        raw = eval_data.get(key)
        if raw is None:
            return "N/A"
        try:
            return f"{float(raw):.2f}".rstrip("0").rstrip(".")
        except (TypeError, ValueError):
            return "N/A"

    scores_data = [
        [Paragraph(f"<b>{h}</b>", bold_body) for h in scores_headers],
        ["Pertinence", _score_str("score_pertinence"),
         "Maîtrise Technique", _score_str("score_maitrise_technique")],
        ["Clarté", _score_str("score_clarte"),
         "Soft Skills", _score_str("score_soft_skills")],
        ["Cohérence", _score_str("score_coherence"),
         "Argumentation", _score_str("score_argumentation")],
    ]
    scores_table = Table(scores_data, colWidths=[2.2 * inch, 1.55 * inch, 2.2 * inch, 1.55 * inch])
    scores_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PRIMARY_COLOR),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ALIGN", (1, 0), (1, -1), "CENTER"),
        ("ALIGN", (3, 0), (3, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(scores_table)
    story.append(Spacer(1, 10))
    return story


def build_forces_faiblesses(
    eval_data: dict[str, Any],
    *,
    h2_style: Any,
    body_style: Any,
    bold_body: Any,
) -> list[Any]:
    """
    Construit la section forces / faiblesses.

    Returns:
        Liste de flowables.
    """
    story: list[Any] = [Paragraph("Points Forts & Axes d'Amélioration", h2_style)]

    forces = eval_data.get("forces", []) or []
    faiblesses = eval_data.get("faiblesses", []) or []
    forces_list = "<br/>".join(f"• {_sanitize_text(f)}" for f in forces)
    faiblesses_list = "<br/>".join(f"• {_sanitize_text(f)}" for f in faiblesses)
    if not forces:
        forces_list = "Aucune force identifiée."
    if not faiblesses:
        faiblesses_list = "Aucune faiblesse identifiée."

    ff_data = [
        [Paragraph("<b>Forces Identifiées</b>", bold_body),
         Paragraph("<b>Faiblesses & Points d'Attention</b>", bold_body)],
        [Paragraph(forces_list, body_style), Paragraph(faiblesses_list, body_style)],
    ]
    ff_table = Table(ff_data, colWidths=[3.75 * inch, 3.75 * inch])
    ff_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, 0), FORCES_BG),
        ("BACKGROUND", (1, 0), (1, 0), FAIBLESSES_BG),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
    ]))
    story.append(ff_table)
    story.append(Spacer(1, 12))
    return story


def build_transcript_detail(
    eval_data: dict[str, Any],
    *,
    h2_style: Any,
    body_style: Any,
    bold_body: Any,
) -> list[Any]:
    """
    Construit la section transcripteur : détail question par question.

    Returns:
        Liste de flowables.
    """
    story: list[Any] = [
        HRFlowable(width="100%", thickness=1, color=PRIMARY_COLOR, spaceAfter=10),
        Paragraph("Transcripteur & Évaluation Question par Question", h2_style),
    ]

    evaluations_detail = eval_data.get("evaluations_detail", []) or []
    if not evaluations_detail:
        story.append(Paragraph(
            "Aucun détail question par question disponible pour ce rapport.",
            body_style,
        ))

    for idx, item in enumerate(evaluations_detail, 1):
        q_text = _sanitize_text(item.get("question", ""))
        r_text = _sanitize_text(item.get("reponse", ""))
        comm = _sanitize_text(item.get("commentaire", ""))

        qr_block: list[Any] = []
        qr_block.append(Paragraph(f"<b>Question {idx} :</b> {q_text}", bold_body))
        qr_block.append(Spacer(1, 2))
        qr_block.append(
            Paragraph(f"<b>Réponse candidat :</b> <i>« {r_text} »</i>", body_style)
            if r_text
            else Paragraph("<b>Réponse candidat :</b> <i>Non disponible</i>", body_style)
        )
        qr_block.append(Spacer(1, 2))
        qr_block.append(Paragraph(f"<b>Analyse Agent :</b> {comm}", body_style))
        qr_block.append(Spacer(1, 6))

        story.append(KeepTogether(qr_block))

    return story


__all__ = [
    "build_forces_faiblesses",
    "build_header",
    "build_scores_table",
    "build_synthese",
    "build_transcript_detail",
]

"""
Génération de rapports PDF d'évaluation candidat (SmartRecrut AI).

Prend la structure JSON d'évaluation (le document candidat MongoDB enrichi
d'un sous-objet `evaluation`) et produit un PDF structuré :
  - en-tête moderne (identité, décision, scores clés)
  - synthèse & justification de la décision
  - tableau des notes sur les 6 critères
  - forces / faiblesses
  - détail question par question (transcripteur + analyse agent)

La fonction accepte des champs manquants (valeurs par défaut neutres) et
assainit tout le texte pour l'encodage WinAnsi : les réponses LLM peuvent
contenir des émojis ou caractères hors-latin que les polices Helvetica de
ReportLab ne savent pas encoder — sans ce nettoyage, doc.build() lève une
UnicodeEncodeError au milieu de la génération.

Contrat d'entrée (report_json) :
  {
      "nom": str, "email": str, "matching_score": float (0-1),
      "evaluation": {
          "score_pertinence": float, "score_clarte": float,
          "score_coherence": float, "score_maitrise_technique": float,
          "score_soft_skills": float, "score_argumentation": float,
          "moyenne_generale": float, "date_entretien": str,
          "decision": str, "decision_justification": str,
          "synthese": str,
          "forces": [str], "faiblesses": [str],
          "evaluations_detail": [
              {"question": str, "reponse": str, "commentaire": str}
          ]
      }
  }
"""

from __future__ import annotations

import io
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# ---------------------------------------------------------------------------
# Charte graphique
# ---------------------------------------------------------------------------

PRIMARY_COLOR = colors.HexColor("#1E3A8A")   # Bleu Nuit / Corporate
SECONDARY_COLOR = colors.HexColor("#0D9488") # Teal / Accent
TEXT_DARK = colors.HexColor("#1F2937")       # Gris Foncé
BG_LIGHT = colors.HexColor("#F3F4F6")        # Gris Clair
RED_ACCENT = colors.HexColor("#DC2626")      # Rouge Rejet
GREEN_ACCENT = colors.HexColor("#16A34A")    # Vert Rétention
AMBER_ACCENT = colors.HexColor("#D97706")    # Orange "À revoir"
FORCES_BG = colors.HexColor("#DCFCE7")       # Vert clair (forces)
FAIBLESSES_BG = colors.HexColor("#FEE2E2")   # Rouge clair (faiblesses)


# ---------------------------------------------------------------------------
# Assainissement du texte pour l'encodage WinAnsi
# ---------------------------------------------------------------------------

def _sanitize_text(value: Any) -> str:
    """
    Convertit une valeur en texte sûr pour les polices WinAnsi de ReportLab.

    Les polices standard (Helvetica) sont limitées à l'encodage WinAnsi :
    tout caractère hors de cet encodage (émojis, symboles techniques, ...)
    fait échouer doc.build() avec une UnicodeEncodeError. On remplace donc
    les caractères non-encodables par approximativement équivalent.
    """
    text = "" if value is None else str(value)
    out: list[str] = []
    for ch in text:
        try:
            ch.encode("cp1252")
            out.append(ch)
        except UnicodeEncodeError:
            # Approximations utiles pour les textes LLM français
            replace = {
                "—": "-", "–": "-", "’": "'", "‘": "'", "“": '"',
                "”": '"', "«": '"', "»": '"', "…": "...", "•": "-",
            }.get(ch, "?")
            out.append(replace)
    return "".join(out)


# ---------------------------------------------------------------------------
# Génération du rapport PDF
# ---------------------------------------------------------------------------

def generate_candidate_pdf_report(report_json: dict) -> bytes:
    """
    Génère le rapport PDF structuré à partir du JSON d'évaluation.

    Args:
        report_json: Structure décrite dans le docstring du module.

    Returns:
        Les octets du fichier PDF.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36,
    )

    styles = getSampleStyleSheet()

    # Styles personnalisés
    title_style = ParagraphStyle(
        "DocTitle", parent=styles["Heading1"],
        fontName="Helvetica-Bold", fontSize=20, leading=24, textColor=PRIMARY_COLOR,
    )
    h2_style = ParagraphStyle(
        "SectionHeading", parent=styles["Heading2"],
        fontName="Helvetica-Bold", fontSize=12, leading=16,
        textColor=PRIMARY_COLOR, spaceBefore=10, spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "BodyDark", parent=styles["Normal"],
        fontName="Helvetica", fontSize=9, leading=12, textColor=TEXT_DARK,
    )
    bold_body = ParagraphStyle(
        "BodyDarkBold", parent=body_style, fontName="Helvetica-Bold",
    )

    story = []

    # ── 1) EN-TÊTE DU RAPPORT ─────────────────────────────────────────
    story.append(Paragraph("SmartRecrut AI — Rapport d'Évaluation", title_style))
    story.append(Spacer(1, 4))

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
    story.append(meta_table)
    story.append(Spacer(1, 10))

    # ── 2) SYNTHÈSE & JUSTIFICATION DE LA DÉCISION ───────────────────
    story.append(Paragraph("Synthèse de l'Évaluation", h2_style))
    synthese = _sanitize_text(eval_data.get("synthese", "")) or "Aucune synthèse disponible."
    story.append(Paragraph(synthese, body_style))
    story.append(Spacer(1, 6))

    story.append(Paragraph("Justification de la Décision :", bold_body))
    justification = _sanitize_text(eval_data.get("decision_justification", "")) or "N/A"
    story.append(Paragraph(justification, body_style))
    story.append(Spacer(1, 10))

    # ── 3) TABLEAU DES SCORES DÉTAILLÉS ──────────────────────────────
    story.append(Paragraph("Détail des Notes Métriques", h2_style))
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

    # ── 4) FORCES ET FAIBLESSES ──────────────────────────────────────
    story.append(Paragraph("Points Forts & Axes d'Amélioration", h2_style))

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

    # ── 5) DÉTAIL DES ÉCHANGES DE L'ENTRETIEN (Q/R) ──────────────────
    story.append(HRFlowable(width="100%", thickness=1, color=PRIMARY_COLOR, spaceAfter=10))
    story.append(Paragraph("Transcripteur & Évaluation Question par Question", h2_style))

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

        qr_block = []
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

    # Génération du PDF
    doc.build(story)
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes

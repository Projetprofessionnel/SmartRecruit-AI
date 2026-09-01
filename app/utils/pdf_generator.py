"""
Module canonique de génération de rapports PDF d'évaluation candidat.

Point d'entrée historique du paquet ``app.utils.pdf``. La logique a été
réorganisée par responsabilité :

- ``pdf/styles.py``    → charte graphique (couleurs, styles) + assainissement WinAnsi
- ``pdf/sections.py``  → construction des sections ReportLab (en-tête, synthèse,
                        tableau des notes, forces/faiblesses, détail Q/R)

Ce module réexporte la fonction publique de génération pour conserver une
compatibilité totale avec les imports existants (``app.utils.pdf_generator``).
"""

from __future__ import annotations

import io
from typing import Any

from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate

from app.utils.pdf.sections import (
    build_forces_faiblesses,
    build_header,
    build_scores_table,
    build_synthese,
    build_transcript_detail,
)
from app.utils.pdf.styles import build_styles


def generate_candidate_pdf_report(report_json: dict) -> bytes:
    """
    Génère le rapport PDF structuré à partir du JSON d'évaluation.

    Args:
        report_json: Structure d'évaluation décrite dans l'ancien monolithe
            (nom, email, matching_score, evaluation {scores, forces, ...}).

    Returns:
        Les octets du fichier PDF.
    """
    candidat_nom = str(report_json.get("nom") or "N/A")

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36,
        title=f"Rapport d'évaluation - {candidat_nom}",
        author=candidat_nom,
    )

    title_style, h2_style, body_style, bold_body = build_styles()

    story: list[Any] = []

    # ── 1) EN-TÊTE DU RAPPORT ─────────────────────────────────────────
    story.extend(
        build_header(report_json, title_style=title_style, body_style=body_style)
    )

    eval_data = report_json.get("evaluation", {}) or {}

    # ── 2) SYNTHÈSE & JUSTIFICATION DE LA DÉCISION ───────────────────
    story.extend(
        build_synthese(
            eval_data,
            h2_style=h2_style,
            body_style=body_style,
            bold_body=bold_body,
        )
    )

    # ── 3) TABLEAU DES SCORES DÉTAILLÉS ──────────────────────────────
    story.extend(
        build_scores_table(eval_data, h2_style=h2_style, bold_body=bold_body)
    )

    # ── 4) FORCES ET FAIBLESSES ──────────────────────────────────────
    story.extend(
        build_forces_faiblesses(
            eval_data,
            h2_style=h2_style,
            body_style=body_style,
            bold_body=bold_body,
        )
    )

    # ── 5) DÉTAIL DES ÉCHANGES DE L'ENTRETIEN (Q/R) ──────────────────
    story.extend(
        build_transcript_detail(
            eval_data,
            h2_style=h2_style,
            body_style=body_style,
            bold_body=bold_body,
        )
    )

    # Génération du PDF
    doc.build(story)
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes


__all__ = ["generate_candidate_pdf_report"]

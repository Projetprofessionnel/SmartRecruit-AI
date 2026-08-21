"""
Charte graphique et assainissement de texte pour les rapports PDF.

Extraits de l'ancien ``app/utils/pdf_generator.py`` : couleurs, polices et
nettoyage WinAnsi (les polices Helvetica de ReportLab ne savent pas encoder
les émojis/caractères hors-latin sans UnicodeEncodeError).
"""

from __future__ import annotations

from typing import Any
from xml.sax.saxutils import escape as escape_xml

from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet

PRIMARY_COLOR = colors.HexColor("#1E3A8A")   # Bleu Nuit / Corporate
SECONDARY_COLOR = colors.HexColor("#0D9488") # Teal / Accent
TEXT_DARK = colors.HexColor("#1F2937")       # Gris Foncé
BG_LIGHT = colors.HexColor("#F3F4F6")        # Gris Clair
RED_ACCENT = colors.HexColor("#DC2626")      # Rouge Rejet
GREEN_ACCENT = colors.HexColor("#16A34A")    # Vert Rétention
AMBER_ACCENT = colors.HexColor("#D97706")    # Orange "À revoir"
FORCES_BG = colors.HexColor("#DCFCE7")       # Vert clair (forces)
FAIBLESSES_BG = colors.HexColor("#FEE2E2")   # Rouge clair (faiblesses)


def _sanitize_text(value: Any) -> str:
    """
    Convertit une valeur en texte sûr pour les paragraphes ReportLab.

    Deux protections sont appliquées :

    1. Neutralisation du balisage : le paraparser de ReportLab interprète les
       chevrons et esperluettes comme du HTML. Sans échappement, un texte
       contenant un chevron non fermé — fréquent dans les réponses de LLM
       (ex. "score < 50", "<<motif>>") — fait échouer ``doc.build()`` avec
       l'erreur « paraparser: syntax error: parse ended with 1 unclosed
       tags ». On passe donc le texte dans ``xml.sax.saxutils.escape`` qui
       produit les entités à l'exécution.
    2. Encodage WinAnsi : les polices standard (Helvetica) sont limitées à
       l'encodage Windows-1252 ; tout caractère hors de cet encodage (émojis,
       symboles techniques, ...) ferait échouer ``doc.build()`` avec une
       UnicodeEncodeError. Ces caractères sont remplacés par une
       approximation proche.
    """
    text = "" if value is None else str(value)

    # 1) Échappement du balisage (ex. < devient < à l'exécution).
    text = escape_xml(text)

    # 2) Encodage WinAnsi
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


def build_styles():
    """
    Construit les styles ReportLab du rapport PDF.

    Returns:
        Tuple (title_style, h2_style, body_style, bold_body).
    """
    styles = getSampleStyleSheet()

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

    return title_style, h2_style, body_style, bold_body


__all__ = [
    "AMBER_ACCENT",
    "BG_LIGHT",
    "FAIBLESSES_BG",
    "FORCES_BG",
    "GREEN_ACCENT",
    "PRIMARY_COLOR",
    "RED_ACCENT",
    "SECONDARY_COLOR",
    "TEXT_DARK",
    "_sanitize_text",
    "build_styles",
]

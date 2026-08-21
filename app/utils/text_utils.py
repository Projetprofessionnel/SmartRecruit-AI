"""
Utilitaires de traitement de texte partagés entre les couches du backend.

Ces fonctions étaient auparavant dupliquées dans plusieurs modules
(``app/agents/sourcing_agent.py``, ``app/infrastructure/providers/context.py``).
Elles sont centralisées ici pour garantir un comportement unique et
testable, sans modifier la sémantique d'aucun appelant.
"""

from __future__ import annotations

import re


def normalize_text(text: str) -> str:
    """
    Nettoie un texte sans dénaturer sa structure.

    Les espaces multiples et les retours à la ligne consécutifs sont
    réduits, puis le texte est supprimé de ses espaces de bordure.

    Args:
        text: Texte brut à normaliser.

    Returns:
        Le texte normalisé.
    """
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

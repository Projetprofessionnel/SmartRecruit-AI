"""
Segmentation des tours de parole d'une transcription d'entretien.

Extrait de l'ancien ``app/evaluation/nlp_evaluator.py`` : découpage du texte
en blocs agent (Professeur Penpen) et candidat, avec marqueurs explicites
puis fallback par alternance.
"""

from __future__ import annotations

import re
from typing import Optional

# Patterns pour identifier qui parle
_AGENT_PATTERNS = [
    r"(?:AGENT|Professeur\s*Penpen|Recruteur|Assistant)\s*[:：]\s*",
    r"^\[AGENT\]",
    r"^AGENT:",
]
_CANDIDAT_PATTERNS = [
    r"(?:CANDIDAT|Interlocuteur|Candidat|Vous|User)\s*[:：]\s*",
    r"^\[CANDIDAT\]",
    r"^CANDIDAT:",
    r"^USER:",
]

_AGENT_RE = re.compile("|".join(_AGENT_PATTERNS), re.IGNORECASE | re.MULTILINE)
_CANDIDAT_RE = re.compile("|".join(_CANDIDAT_PATTERNS), re.IGNORECASE | re.MULTILINE)


def split_transcript(transcript: str) -> tuple[str, str]:
    """
    Sépare la transcription en deux blocs : agent (Professeur Penpen)
    et candidat.

    Stratégie :
    1. Si le texte contient des marqueurs explicites (AGENT:/CANDIDAT:),
       on segmente par tour.
    2. Sinon, on utilise une heuristique simple : on alterne les tours
       et on attribue les tours pairs à l'agent, impairs au candidat.

    Retourne (texte_agent, texte_candidat).
    """
    if not transcript or not transcript.strip():
        return "", ""

    text = transcript.strip()

    # Essaie d'abord une segmentation par marqueurs explicites
    agent_parts: list[str] = []
    candidat_parts: list[str] = []

    # Divise par lignes
    lines = text.split("\n")
    current_speaker: Optional[str] = None
    current_buffer: list[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            if current_buffer and current_speaker:
                block = " ".join(current_buffer)
                if current_speaker == "agent":
                    agent_parts.append(block)
                else:
                    candidat_parts.append(block)
                current_buffer = []
                current_speaker = None
            continue

        # Détecte le locuteur
        if _AGENT_RE.match(stripped):
            if current_buffer and current_speaker:
                block = " ".join(current_buffer)
                if current_speaker == "agent":
                    agent_parts.append(block)
                else:
                    candidat_parts.append(block)
            current_buffer = [_AGENT_RE.sub("", stripped).strip()]
            current_speaker = "agent"
        elif _CANDIDAT_RE.match(stripped):
            if current_buffer and current_speaker:
                block = " ".join(current_buffer)
                if current_speaker == "agent":
                    agent_parts.append(block)
                else:
                    candidat_parts.append(block)
            current_buffer = [_CANDIDAT_RE.sub("", stripped).strip()]
            current_speaker = "candidat"
        else:
            current_buffer.append(stripped)

    # Flush le dernier buffer
    if current_buffer and current_speaker:
        block = " ".join(current_buffer)
        if current_speaker == "agent":
            agent_parts.append(block)
        else:
            candidat_parts.append(block)

    if agent_parts or candidat_parts:
        return "\n".join(agent_parts), "\n".join(candidat_parts)

    # Fallback : pas de marqueurs → on alterne ligne par ligne
    all_lines = [l.strip() for l in lines if l.strip()]
    agent_lines: list[str] = []
    cand_lines: list[str] = []

    # Heuristique : l'agent commence, puis alternance
    for i, line in enumerate(all_lines):
        if i % 2 == 0:
            agent_lines.append(line)
        else:
            cand_lines.append(line)

    return "\n".join(agent_lines), "\n".join(cand_lines)


def avg_sentence_len(text: str) -> float:
    """Calcule la longueur moyenne des phrases dans un texte."""
    sentences = re.split(r"[.!?]+", text)
    sentences = [s.strip() for s in sentences if s.strip()]
    if not sentences:
        return 0.0
    total_words = sum(len(s.split()) for s in sentences)
    return total_words / len(sentences)


def clamp_score(value: float, lo: float = 1.0, hi: float = 10.0) -> float:
    """Contraint un score dans l'intervalle [lo, hi]."""
    return max(lo, min(hi, value))


__all__ = [
    "avg_sentence_len",
    "clamp_score",
    "split_transcript",
]

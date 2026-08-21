"""
Extraction des paires Question/Réponse d'une transcription LiveKit.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

logger = logging.getLogger("smartrecrut-ai-agent")

_AGENT_PATTERNS = [
    r"(?:AGENT|Professeur\s*Penpen|Recruteur|Assistant)\s*[:：]\s*",
    r"^\[AGENT\]\s*",
    r"^AGENT:\s*",
]
_CANDIDAT_PATTERNS = [
    r"(?:CANDIDAT|Interlocuteur|Candidat|Vous|User)\s*[:：]\s*",
    r"^\[CANDIDAT\]\s*",
    r"^CANDIDAT:\s*",
    r"^USER:\s*",
]


def extract_qa_pairs(transcript: str) -> list[dict[str, str]]:
    """
    Extrait les paires Question/Réponse d'une transcription d'entretien.

    La transcription doit contenir des marqueurs AGENT:/CANDIDAT: (ou
    similaires). Les segments consécutifs d'un même locuteur sont fusionnés ;
    en l'absence de marqueurs, un fallback alterne ligne à ligne.

    Args:
        transcript: La transcription brute de l'entretien.

    Returns:
        Liste de dicts {"question": str, "reponse": str} dans l'ordre
        chronologique.
    """
    if not transcript or not transcript.strip():
        return []

    agent_re = re.compile("|".join(_AGENT_PATTERNS), re.IGNORECASE | re.MULTILINE)
    candidat_re = re.compile("|".join(_CANDIDAT_PATTERNS), re.IGNORECASE | re.MULTILINE)

    lines = transcript.split("\n")
    turns: list[tuple[str, str]] = []  # (speaker: "agent"|"candidat", text)

    def flush(speaker: str, buffer: list[str]) -> None:
        """Fusionne les segments consécutifs du même locuteur."""
        text = " ".join(buffer).strip()
        if not text:
            return
        if turns and turns[-1][0] == speaker:
            prev_speaker, prev_text = turns[-1]
            turns[-1] = (prev_speaker, prev_text + " " + text)
        else:
            turns.append((speaker, text))

    current_speaker: Optional[str] = None
    current_buffer: list[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            if current_buffer and current_speaker:
                flush(current_speaker, current_buffer)
                current_buffer = []
                current_speaker = None
            continue

        if agent_re.match(stripped):
            if current_buffer and current_speaker:
                flush(current_speaker, current_buffer)
            current_buffer = [agent_re.sub("", stripped).strip()]
            current_speaker = "agent"
        elif candidat_re.match(stripped):
            if current_buffer and current_speaker:
                flush(current_speaker, current_buffer)
            current_buffer = [candidat_re.sub("", stripped).strip()]
            current_speaker = "candidat"
        else:
            current_buffer.append(stripped)

    if current_buffer and current_speaker:
        flush(current_speaker, current_buffer)

    # Fallback : aucun marqueur détecté → alternance ligne à ligne.
    if not any(s == "agent" for s, _ in turns) and not any(s == "candidat" for s, _ in turns):
        turns = []
        for i, line in enumerate(lines):
            stripped = line.strip()
            if not stripped:
                continue
            speaker = "agent" if i % 2 == 0 else "candidat"
            flush(speaker, [stripped])

    # Reconstruit les paires Q/R : chaque question agent → réponse candidat.
    qa_pairs: list[dict[str, str]] = []
    i = 0
    while i < len(turns) - 1:
        speaker, text = turns[i]
        if speaker == "agent":
            for j in range(i + 1, len(turns)):
                if turns[j][0] == "candidat":
                    qa_pairs.append({
                        "question": text,
                        "reponse": turns[j][1],
                    })
                    break
        i += 1

    # Si toujours pas de paires, tout le texte agent/candidat forme une paire.
    if not qa_pairs:
        all_candidat = " ".join(t for s, t in turns if s == "candidat")
        all_agent = " ".join(t for s, t in turns if s == "agent")
        if all_agent and all_candidat:
            qa_pairs.append({
                "question": all_agent,
                "reponse": all_candidat,
            })

    logger.info("Extraction Q/R : %d paires trouvées dans la transcription.", len(qa_pairs))
    return qa_pairs

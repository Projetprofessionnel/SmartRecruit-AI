"""
Configuration du tour de parole de l'agent LiveKit.
"""

from __future__ import annotations

from typing import Any, Dict


def build_turn_handling_kwargs() -> Dict[str, Any]:
    """
    Retourne les kwargs à passer à ``AgentSession`` pour la gestion du tour
    de parole.

    Utilise l'API ``TurnHandlingOptions`` (TypedDict, v2+) avec les sous-clés
    ``endpointing`` / ``interruption`` / ``preemptive_generation`` au lieu des
    paramètres dépréciés (``min_endpointing_delay``, etc.) qui seront
    supprimés dans livekit-agents 2.0.

    Ces réglages rendent le VAD/endpointing plus patient afin d'éviter de
    couper la parole sur des connexions à latence instable (réseau mobile) et
    de réduire les faux positifs d'interruption.
    """
    return {
        "turn_detection": "vad",
        "turn_handling": {
            "endpointing": {
                "min_delay": 1.8,
                "max_delay": 3.2,
            },
            "interruption": {
                "enabled": True,
                "min_interruption_duration": 1.3,
                "resume_false_interruption": True,
            },
            "preemptive_generation": {
                "enabled": False,
            },
        },
    }

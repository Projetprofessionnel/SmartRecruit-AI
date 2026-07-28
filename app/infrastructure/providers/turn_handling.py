def build_turn_handling_kwargs() -> dict:
    """
    Retourne les kwargs à passer à AgentSession pour la gestion du tour de parole.

    Utilise l'API TurnHandlingOptions (TypedDict, v2+) avec les sous-clés
    endpointing/interruption/preemptive_generation au lieu des paramètres
    dépréciés (min_endpointing_delay, etc.) qui seront supprimés dans
    livekit-agents 2.0.

    Pourquoi ces réglages ?
    - Sur des connexions à latence instable (ex : réseau mobile), les micro-coupures
      et hésitations peuvent faire croire au système que le candidat a terminé
      alors qu'il est encore en train de parler.
    - Objectif : rendre le VAD/endpointing plus "patient" pour éviter de couper
      la parole, et réduire les faux positifs d'interruption.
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
                "min_interruption_duration": 0.8,
                "resume_false_interruption": True,
            },
            "preemptive_generation": {
                "enabled": False,
            },
        },
    }

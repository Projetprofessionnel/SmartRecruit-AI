from livekit.agents import TurnHandlingOptions


def build_turn_handling():
    """
    Construit la configuration de gestion du tour de parole.

    Pourquoi ces réglages ?
    - En pratique, sur des connexions à latence instable (ex: réseau mobile),
      les micro-coupures et hésitations peuvent faire croire au système que
      le candidat a terminé alors qu’il est encore en train de parler.
    - Objectif : rendre le VAD/endpointing plus "patient" pour éviter de couper
      la parole, et diminuer l’agressivité du TTS préemptif pour éviter un
      chevauchement sur bruit/hésitation.

    Séparation implicite "silence court" vs "silence long"
    - endpointing.min_delay augmente : un court silence (hésitation) ne déclenche
      pas immédiatement la fin de tour.
    - endpointing.max_delay augmente : on attend un silence plus durable avant
      de considérer que la réponse est terminée.

    Note : on garde la structure et la compatibilité SDK intactes (mêmes clés
    TurnHandlingOptions), seule la valeur de certains paramètres est ajustée.
    """
    return TurnHandlingOptions(
        turn_detection="vad",
        endpointing={
            "mode": "dynamic",
            # Silence court (hésitation) : toléré davantage avant de conclure "fin".
            "min_delay": 1.8,
            # Silence long (fin réelle) : on attend un intervalle plus durable.
            "max_delay": 3.2,
        },
        interruption={
            # Si le candidat reprend, on autorise une reprise un peu plus "souple".
            "mode": "adaptive",
            "min_duration": 0.8,
            "resume_false_interruption": True,
        },
        preemptive_generation={
            "enabled": True,
            # Moins agressif : ne pas lancer un TTS préemptif sur un simple bruit/hésitation.
            "preemptive_tts": False,
            # Limites conservées pour éviter des comportements extrêmes.
            "max_speech_duration": 10.0,
            "max_retries": 2,
        },
    )

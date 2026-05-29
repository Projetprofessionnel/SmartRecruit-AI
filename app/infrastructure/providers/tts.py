from livekit.agents import inference


def build_tts():
    """
    Fabrique la brique TTS (Text-To-Speech).

    Rôle :
    - Convertir le texte produit par le LLM en audio vocal pour le candidat.
    - C'est la "sortie" audible du système.

    Note :
    - On garde exactement les mêmes paramètres (modèle/voix/langue) pour
      préserver le comportement existant et éviter toute régression.
    """
    return inference.TTS(
        model="cartesia/sonic-3",
        voice="9626c31c-bec5-4cca-baa8-f8ba9e84c8bc",
        language="fr",
    )

from livekit.plugins.cartesia import TTS


def build_tts():
    """
    Fabrique la brique TTS (Text-To-Speech).

    Rôle :
    - Convertir le texte produit par le LLM en audio vocal pour le candidat.
    - C'est la "sortie" audible du système.

    Nécessite la variable d'environnement CARTESIA_API_KEY.

    Modèle : Cartesia Sonic-3 — voix naturelle, faible latence, bon français.
    """
    return TTS(
        model="sonic-3",
        voice="9626c31c-bec5-4cca-baa8-f8ba9e84c8bc",
        language="fr",
    )

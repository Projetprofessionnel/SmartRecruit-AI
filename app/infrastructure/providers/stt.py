from livekit.plugins.deepgram import STT


def build_stt():
    """
    Fabrique la brique STT (Speech-To-Text).

    Rôle :
    - Convertir la voix du candidat (audio) en texte utilisable par le LLM.
    - En pratique, c'est votre "entrée cognitive" pour tout le flux vocal.

    Nécessite la variable d'environnement DEEPGRAM_API_KEY.
    Modèle : Deepgram Nova-3 (français) — bonne reconnaissance du français
    africain/européen, faible latence.
    """
    return STT(
        model="nova-3",
        language="fr",
    )

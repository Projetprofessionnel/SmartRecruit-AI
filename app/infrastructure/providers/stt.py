from livekit.agents import inference


def build_stt():
    """
    Fabrique la brique STT (Speech-To-Text).

    Rôle :
    - Convertir la voix du candidat (audio) en texte utilisable par le LLM.
    - En pratique, c'est votre "entrée cognitive" pour tout le flux vocal.

    Note :
    - On conserve le même modèle que dans l’implémentation actuelle afin de
      ne pas casser le comportement existant.
    """
    return inference.STT(model="deepgram/nova-3:fr")

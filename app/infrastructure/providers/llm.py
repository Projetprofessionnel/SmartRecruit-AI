from livekit.agents import inference


def build_llm():
    """
    Fabrique la brique LLM (Reasoning / génération de texte).

    Rôle dans le pipeline :
    - STT convertit la voix en texte
    - LLM prend ce texte + le system prompt (et éventuellement l’historique)
      pour produire une réponse “parlée” (pas trop longue, une question à la fois)
    - ensuite la TTS convertit la réponse texte en audio

    Pourquoi c’est important ici :
    - on ne touche pas aux règles d’entretien : elles sont portées par le prompt
      (cf. RecruteurAgent)
    - ce module se limite à renvoyer un LLM configuré

    Note :
    - On conserve le même modèle que l’implémentation actuelle pour éviter
      toute régression de comportement (style de réponse, latence, etc.).
    """
    return inference.LLM(model="openai/gpt-5.3-chat-latest")

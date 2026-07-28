from livekit.plugins.openai import LLM


def build_llm():
    """
    Fabrique la brique LLM (Reasoning / génération de texte).

    Rôle dans le pipeline :
    - STT convertit la voix en texte
    - LLM prend ce texte + le system prompt (et éventuellement l'historique)
      pour produire une réponse "parlée" (pas trop longue, une question à la fois)
    - ensuite la TTS convertit la réponse texte en audio

    Nécessite la variable d'environnement OPENAI_API_KEY.

    Modèle : GPT-5.3 (dernier) — bonne qualité de réponse, latence raisonnable
    pour un flux vocal.
    """
    return LLM(model="gpt-5.3-chat-latest")

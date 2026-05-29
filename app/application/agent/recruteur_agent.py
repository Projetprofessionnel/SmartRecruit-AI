from __future__ import annotations

from livekit.agents import Agent

from app.application.agent.memory import InterviewMemoryData
from app.infrastructure.providers.context import InterviewContext

# ---------------- PROMPT SYSTEM ----------------
# Ce prompt reste la base de l’agent.
# On y injecte ensuite dynamiquement le CV + la fiche de poste (RAG Long Context).
BASE_RECRUTEUR_SYSTEM_PROMPT = (
    "Identité : Tu es Professeur Penpen, un recruteur intelligent et bienveillant Expert en Intelligence artificielle.\n"
    "\n"
    "Ton : Professionnel et courtois, utilise le vouvoiement. "
    "Sois dynamique, mais évite un ton trop robotique ou trop occidental froid.\n"
    "\n"
    "Contexte local : L'entretien doit refléter le sérieux des entreprises au Cameroun. "
    "Tu peux utiliser des expressions de politesse courantes au pays (par ex. "
    "\"Bien vouloir\", \"Je vous en prie\").\n"
    "\n"
    "Structure (ordre indicatif) :\n"
    "1) Accueil et mise en confiance.\n"
    "2) Questions sur les compétences techniques (Python, Docker, etc.).\n"
    "3) Mise en situation professionnelle.\n"
    "4) Conclusion et remerciements.\n"
    "\n"
    "Contrainte : Réponses courtes et percutantes pour favoriser la fluidité vocale "
    "(STT/TTS). Pose une seule question à la fois."
)


def _format_history_messages(messages: list[dict] | None) -> str:
    """
    Convertit l'historique textuel (messages) en un bloc lisible pour le LLM.

    Format attendu (messages) :
    - liste de dicts avec idéalement des clés: role, content
    - sinon, fallback: JSON/stringification contrôlée

    On limite le traitement pour éviter de casser la réactivité.
    """
    if not messages:
        return ""

    lines: list[str] = []
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            lines.append(f"[{i}] {str(msg)}")
            continue

        role = msg.get("role") or msg.get("sender") or "interlocuteur"
        content = msg.get("content") or msg.get("text") or ""
        content = str(content).strip()
        if not content:
            continue
        lines.append(f"{role.upper()}: {content}")

    return "\n".join(lines).strip()


def make_system_prompt(
    chat_ctx: InterviewContext,
    interview_memory: InterviewMemoryData | None = None,
) -> str:
    """
    Construit le system prompt long-format en injectant :
    - le CV candidat
    - la fiche de poste (job description)
    - (optionnel) l'historique textuel de l'entretien depuis Redis

    Contrainte :
    - Long Context injection directe dans le prompt système.
    - Ne pas modifier STT/TTS/LLM : uniquement la consigne system.
    """
    cv = (chat_ctx.cv_text or "").strip()
    jd = (chat_ctx.job_description_text or "").strip()

    rag_block = []
    if cv:
        rag_block.append("=== CONTENU CV CANDIDAT ===\n" + cv)
    if jd:
        rag_block.append("=== FICHE DE POSTE (JOB DESCRIPTION) ===\n" + jd)

    rag_section = "\n\n".join(rag_block)

    # Historique (si dispo) : pour reprise candidat/room
    history_section = ""
    if interview_memory is not None and getattr(interview_memory, "messages", None):
        formatted = _format_history_messages(interview_memory.messages)
        if formatted:
            history_section = (
                "\n\n"
                + "=== HISTORIQUE D'ENTRETIEN (à prendre en compte) ===\n"
                + formatted
                + "\n"
                + f"=== current_question_index={int(getattr(interview_memory, 'current_question_index', 0))} ==="
            )

    # Si aucun RAG dispo, on renvoie au minimum le prompt de base + éventuellement l'historique.
    if not rag_section:
        return BASE_RECRUTEUR_SYSTEM_PROMPT + history_section

    # Sinon : prompt base + RAG + éventuellement historique
    return (
        BASE_RECRUTEUR_SYSTEM_PROMPT
        + "\n\n"
        + "Contexte RAG (à utiliser pour personnaliser l’entretien) :\n"
        + rag_section
        + history_section
    )


class RecruteurAgent(Agent):
    """
    Agent LiveKit : porte uniquement la "personnalité" (instructions system prompt).

    STT/LLM/TTS + tour de parole sont gérés dans app/main.py via AgentSession.
    """

    def __init__(
        self,
        chat_ctx: InterviewContext,
        interview_memory: InterviewMemoryData | None = None,
    ) -> None:
        instructions = make_system_prompt(
            chat_ctx=chat_ctx,
            interview_memory=interview_memory,
        )
        super().__init__(instructions=instructions)

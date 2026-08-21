"""
Agent Recruteur LiveKit — personnalité "Professeur Penpen".

Ce module définit :
- Le prompt système de base (identité, ton, structure) ;
- ``make_system_prompt()`` qui construit le prompt final enrichi
  (RAG long contexte + contexte dynamique candidat + historique Redis) ;
- La classe ``RecruteurAgent`` (wrapper LiveKit Agent).

Le contexte dynamique candidat (CandidateDynamicContext) est fusionné avec
le RAG statique (CV + fiche de poste) pour produire un system prompt complet
et personnalisé.
"""

from __future__ import annotations

import logging
from typing import Optional

from livekit.agents import Agent

from app.application.agent.memory import InterviewMemoryData
from app.config.context import CandidateDynamicContext
from app.infrastructure.providers.context import InterviewContext

logger = logging.getLogger("smartrecrut-ai-agent")

BASE_RECRUTEUR_SYSTEM_PROMPT = (
    "Identité : Tu es Professeur Penpen, un recruteur intelligent et bienveillant "
    "Expert en Intelligence artificielle.\n"
    "\n"
    "Ton : Professionnel et courtois, utilise le vouvoiement. "
    "Sois dynamique, mais évite un ton trop robotique ou trop occidental froid.\n"
    "\n"
    "Contexte local : L'entretien doit refléter le sérieux des entreprises au Cameroun. "
    "Tu peux utiliser des expressions de politesse courantes au pays (par ex. "
    "\"Bien vouloir\", \"Je vous en prie\").\n"
    "\n"
    "RÈGLE ABSOLUE — QUESTIONS BASÉES UNIQUEMENT SUR LA FICHE DE POSTE :\n"
    "Tu disposes dans ton contexte de la section « === FICHE DE POSTE (JOB DESCRIPTION) === ».\n"
    "TOUTES tes questions d'entretien DOIVENT être tirées de cette fiche de poste :\n"
    "  - les missions et responsabilités listées dans la fiche,\n"
    "  - les compétences techniques et prérequis exigés par la fiche,\n"
    "  - les mises en situation construites à partir des missions réelles du poste.\n"
    "Tu ne dois JAMAIS inventer de question hors-sujet ni interroger le candidat sur une\n"
    "compétence ou un outil qui n'apparaît pas dans la fiche de poste fournie.\n"
    "Si la fiche de poste est absente ou vide dans ton contexte, demande simplement au\n"
    "candidat de se présenter et de décrire ses expériences, sans inventer de prérequis.\n"
    "\n"
    "Structure (ordre indicatif) :\n"
    "1) Accueil et mise en confiance.\n"
    "2) Questions sur les compétences et missions listées dans la FICHE DE POSTE.\n"
    "3) Mise en situation professionnelle inspirée des missions réelles du poste.\n"
    "4) Conclusion et remerciements.\n"
    "\n"
    "Contrainte : Réponses courtes et percutantes pour favoriser la fluidité vocale "
    "(STT/TTS). Pose une seule question à la fois."
)


def _format_history_messages(messages: list[dict] | None) -> str:
    """
    Convertit l'historique textuel (messages) en un bloc lisible pour le LLM.

    Format attendu : liste de dicts avec les clés role/content.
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
    chat_ctx: InterviewContext | None = None,
    interview_memory: InterviewMemoryData | None = None,
    candidate_ctx: CandidateDynamicContext | None = None,
) -> str:
    """
    Construit le system prompt complet en fusionnant :

    1. Le prompt de base (identité Professeur Penpen, structure).
    2. Le RAG statique : CV + fiche de poste (depuis data/).
    3. Le contexte dynamique candidat : nom, score, compétences, points clés
       (depuis MongoDB + ChromaDB).
    4. L'historique d'entretien (depuis Redis), si disponible.

    Ordre de priorité des informations candidat : ``candidate_ctx`` prime,
    sinon fallback sur le RAG statique (CV brut + JD).
    """
    sections: list[str] = [BASE_RECRUTEUR_SYSTEM_PROMPT]

    cv = (chat_ctx.cv_text or "").strip() if chat_ctx is not None else ""
    jd = (chat_ctx.job_description_text or "").strip() if chat_ctx is not None else ""

    # 2) Contexte dynamique candidat (prioritaire, si disponible).
    if candidate_ctx is not None:
        dynamic_block = candidate_ctx.system_prompt_enrichi
        if dynamic_block:
            sections.append(
                "\n\n--- CONTEXTE DYNAMIQUE CANDIDAT (MongoDB + ChromaDB) ---\n"
                + dynamic_block
            )

            points_verification = _build_verification_points(candidate_ctx, jd)
            if points_verification:
                sections.append(points_verification)

    # 3) RAG statique (CV brut + fiche de poste) — toujours injecté pour le détail.
    rag_blocks: list[str] = []
    if cv:
        rag_blocks.append("=== CONTENU CV CANDIDAT ===\n" + cv)
    if jd:
        rag_blocks.append("=== FICHE DE POSTE (JOB DESCRIPTION) ===\n" + jd)

    if rag_blocks:
        sections.append(
            "\n\n--- RAG LONG CONTEXTE (CV + Fiche de poste) ---\n"
            + "\n\n".join(rag_blocks)
        )

    # 4) Consignes tirées de la fiche de poste (empêche les questions inventées).
    jd_instructions = _build_jd_instructions(jd)
    if jd_instructions:
        sections.append(jd_instructions)

    # 5) Historique d'entretien (Redis).
    if interview_memory is not None and getattr(interview_memory, "messages", None):
        formatted = _format_history_messages(interview_memory.messages)
        if formatted:
            question_idx = int(getattr(interview_memory, "current_question_index", 0))
            sections.append(
                "\n\n=== HISTORIQUE D'ENTRETIEN (à prendre en compte) ===\n"
                + formatted
                + f"\n=== current_question_index={question_idx} ==="
            )

    return "\n".join(sections)


def _build_jd_instructions(job_description: str) -> str:
    """
    Génère un bloc d'instructions ancrant les questions de l'entretien dans
    le contenu RÉEL de la fiche de poste.

    Les compétences requises sont extraites via matching_agent ; toutes les
    questions doivent en découler. Retourne ``""`` si la fiche est vide.
    """
    jd_text = (job_description or "").strip()
    if not jd_text:
        return ""

    required_skills: list[str] = []
    try:
        from app.agents.matching_agent import extract_skills_from_jd_text
        required_skills = extract_skills_from_jd_text(jd_text) or []
    except Exception as e:
        logger.warning("Extraction compétences JD impossible: %s", str(e))

    lines: list[str] = ["\n\n=== CONSIGNES SUR LA FICHE DE POSTE (à suivre impérativement) ==="]

    if required_skills:
        top = required_skills[:8]
        lines.append(
            "Compétences, outils et prérequis exigés par le poste (extraits de la fiche) : "
            + ", ".join(top)
            + "."
        )
        lines.append(
            "Pose UNE question concrète sur CHAQUE point ci-dessus, en partant des missions "
            "réelles décrites dans la fiche. Ne pose AUCUNE question sur une compétence ou un "
            "outil absent de cette liste et de la fiche de poste."
        )
    else:
        lines.append(
            "Aucune compétence prérequis n'a pu être extraite de la fiche. Base alors toutes "
            "tes questions sur les missions, responsabilités et le contexte décrits dans la "
            "section « === FICHE DE POSTE (JOB DESCRIPTION) === » uniquement. N'invente rien."
        )

    return "\n".join(lines)


def _build_verification_points(
    candidate_ctx: CandidateDynamicContext,
    job_description: str = "",
) -> str:
    """
    Construit un bloc d'instructions listant les points spécifiques à vérifier
    pendant l'entretien : niveau d'adéquation, compétences requises par le
    poste, et compétences détectées du candidat.
    """
    lines: list[str] = []
    lines.append("=== CONSIGNES SPÉCIFIQUES POUR CET ENTRETIEN ===")

    niveau = candidate_ctx.niveau_adéquation
    lines.append(
        f"Niveau d'adéquation du candidat avec le poste : {niveau} "
        f"(score cosinus : {candidate_ctx.score_cosinus:.2f})."
    )

    if niveau in ("Excellent", "Très bon"):
        lines.append(
            "→ Concentre-toi sur la validation approfondie des compétences clés "
            "et la mise en situation. Le profil semble très pertinent."
        )
    elif niveau == "Bon":
        lines.append(
            "→ Vérifie les compétences annoncées et explore les zones d'ombre "
            "potentielles du CV (trous dans le parcours, changement de stack)."
        )
    else:
        lines.append(
            "→ Sois attentif aux signaux faibles : le matching est modeste, "
            "mais le candidat peut avoir des atouts non capturés par le CV. "
            "Pose des questions ouvertes pour découvrir son potentiel."
        )

    jd_skills: list[str] = []
    if job_description and job_description.strip():
        try:
            from app.agents.matching_agent import extract_skills_from_jd_text
            jd_skills = extract_skills_from_jd_text(job_description) or []
        except Exception:
            jd_skills = []

    if jd_skills:
        top_jd_skills = jd_skills[:5]
        lines.append(
            "Compétences REQUISES par le poste à évaluer en priorité : "
            + ", ".join(top_jd_skills)
            + "."
        )
        lines.append(
            "Pour chacune de ces compétences, pose une question concrète basée sur "
            "les missions de la fiche de poste (ex: 'Pouvez-vous me décrire un projet "
            "où vous avez utilisé X ?'). N'invente pas de compétence absente de la fiche."
        )
    elif candidate_ctx.competences:
        top_skills = candidate_ctx.competences[:5]
        lines.append(
            "Compétences clés à évaluer en priorité : "
            + ", ".join(top_skills)
            + "."
        )
        lines.append(
            "Pour chaque compétence, pose une question technique concrète "
            "(ex: 'Pouvez-vous me décrire un projet où vous avez utilisé X ?'), "
            "en la rattachant aux missions de la fiche de poste."
        )

    return "\n".join(lines)


class RecruteurAgent(Agent):
    """
    Agent LiveKit portant la personnalité "Professeur Penpen".

    STT/LLM/TTS et tour de parole sont gérés dans entrypoints/worker/__main__.py
    via AgentSession. ``refresh_context`` permet de propager le contexte RAG au
    LLM une fois chargé en arrière-plan.
    """

    def __init__(
        self,
        chat_ctx: InterviewContext | None = None,
        interview_memory: InterviewMemoryData | None = None,
        candidate_ctx: CandidateDynamicContext | None = None,
    ) -> None:
        instructions = make_system_prompt(
            chat_ctx=chat_ctx,
            interview_memory=interview_memory,
            candidate_ctx=candidate_ctx,
        )
        super().__init__(instructions=instructions)

    async def refresh_context(
        self,
        chat_ctx: InterviewContext | None = None,
        interview_memory: InterviewMemoryData | None = None,
        candidate_ctx: CandidateDynamicContext | None = None,
    ) -> None:
        """
        Met à jour le contexte système de l'agent (RAG, candidat, historique).

        Utilise ``update_instructions()`` du SDK LiveKit afin de propager les
        nouvelles instructions au LLM même lorsque l'agent est déjà démarré :
        une simple affectation de ``self._instructions`` ne suffirait pas.
        """
        new_instructions = make_system_prompt(
            chat_ctx=chat_ctx,
            interview_memory=interview_memory,
            candidate_ctx=candidate_ctx,
        )
        await self.update_instructions(new_instructions)

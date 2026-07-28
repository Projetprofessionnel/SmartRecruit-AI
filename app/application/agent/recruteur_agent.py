"""
Agent Recruteur LiveKit — personnalité "Professeur Penpen".

Ce module définit :
- Le prompt système de base (identité, ton, structure)
- La fonction `make_system_prompt()` qui construit le prompt final enrichi
  (RAG long contexte + contexte dynamique candidat + historique Redis)
- La classe `RecruteurAgent` (wrapper LiveKit Agent)

Le contexte dynamique candidat (CandidateDynamicContext) est fusionné
avec le RAG statique (CV + fiche de poste) pour produire un system prompt
complet et personnalisé.
"""

from __future__ import annotations

from typing import Optional

from livekit.agents import Agent

from app.application.agent.memory import InterviewMemoryData
from app.infrastructure.providers.context import InterviewContext
from app.config.context import CandidateDynamicContext

# ---------------- PROMPT SYSTEM DE BASE ----------------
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

    Format attendu (messages) : liste de dicts avec clés role/content.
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

    1. Le prompt de base (identité Professeur Penpen, structure)
    2. Le RAG statique : CV + fiche de poste (depuis data/)
    3. Le contexte dynamique candidat : nom, score matching, compétences,
       points clés à vérifier (depuis MongoDB + ChromaDB)
    4. L'historique d'entretien (depuis Redis), si disponible

    Ordre de priorité pour les informations candidat :
    - Si `candidate_ctx` est fourni → il prime (contexte dynamique enrichi)
    - Sinon → fallback sur le RAG statique (CV brut + JD)

    Contrainte : ne pas dépasser ~4000 tokens dans le prompt système.
    """
    # ------------------------------------------------------------------
    # 1) Prompt de base (toujours présent)
    # ------------------------------------------------------------------
    sections: list[str] = [BASE_RECRUTEUR_SYSTEM_PROMPT]

    # ------------------------------------------------------------------
    # 2) Contexte dynamique candidat (prioritaire, si disponible)
    # ------------------------------------------------------------------
    if candidate_ctx is not None:
        dynamic_block = candidate_ctx.system_prompt_enrichi
        if dynamic_block:
            sections.append(
                "\n\n--- CONTEXTE DYNAMIQUE CANDIDAT (MongoDB + ChromaDB) ---\n"
                + dynamic_block
            )

            # Ajoute les points clés formatés pour le LLM
            points_verification = _build_verification_points(candidate_ctx)
            if points_verification:
                sections.append(points_verification)

    # ------------------------------------------------------------------
    # 3) RAG statique (CV brut + fiche de poste) — toujours injecté
    #    même si le contexte dynamique existe, car il apporte le détail
    # ------------------------------------------------------------------
    cv = (chat_ctx.cv_text or "").strip() if chat_ctx is not None else ""
    jd = (chat_ctx.job_description_text or "").strip() if chat_ctx is not None else ""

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

    # ------------------------------------------------------------------
    # 4) Historique d'entretien (Redis)
    # ------------------------------------------------------------------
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


def _build_verification_points(candidate_ctx: CandidateDynamicContext) -> str:
    """
    Construit un bloc d'instructions pour le LLM listant les points
    spécifiques à vérifier pendant l'entretien.

    Basé sur :
    - Le score de matching (niveau d'adéquation)
    - Les compétences détectées
    - La fiche de poste (via les mots-clés extraits)
    """
    lines: list[str] = []
    lines.append("=== CONSIGNES SPÉCIFIQUES POUR CET ENTRETIEN ===")

    # Niveau d'adéquation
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

    # Compétences à valider
    if candidate_ctx.competences:
        top_skills = candidate_ctx.competences[:5]
        lines.append(
            "Compétences clés à évaluer en priorité : "
            + ", ".join(top_skills)
            + "."
        )
        lines.append(
            "Pour chaque compétence, pose une question technique concrète "
            "(ex: 'Pouvez-vous me décrire un projet où vous avez utilisé X ?')."
        )

    return "\n".join(lines)


class RecruteurAgent(Agent):
    """
    Agent LiveKit : porte la "personnalité" (instructions system prompt).

    STT/LLM/TTS + tour de parole sont gérés dans entrypoints/worker.py
    via AgentSession.

    Permet la mise à jour dynamique des instructions via `update_instructions()`
    pour injecter le contexte RAG une fois chargé en arrière-plan.

    Paramètres :
    - chat_ctx : contexte RAG statique (CV + JD depuis fichiers)
    - interview_memory : historique Redis (optionnel)
    - candidate_ctx : contexte dynamique candidat (MongoDB + ChromaDB, optionnel)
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

    def refresh_context(self,
        chat_ctx: InterviewContext | None = None,
        interview_memory: InterviewMemoryData | None = None,
        candidate_ctx: CandidateDynamicContext | None = None,
    ) -> None:
        """Met à jour le contexte système de l'agent (RAG, candidat, historique)."""
        self._instructions = make_system_prompt(
            chat_ctx=chat_ctx,
            interview_memory=interview_memory,
            candidate_ctx=candidate_ctx,
        )

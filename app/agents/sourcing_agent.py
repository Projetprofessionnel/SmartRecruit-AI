"""
Agent de sourcing : extraction structurée des CV (PDF → structuré) et extraction
depuis texte brut via Gemini.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import pydantic
from pydantic import BaseModel, Field as PydanticField

logger = logging.getLogger("smartrecrut-ai-agent")


# ---------------- SCHÉMA PYDANTIC POUR GEMINI STRUCTURED OUTPUT ----------------


class LangueItem(BaseModel):
    langue: str
    niveau: str


class ExperienceItem(BaseModel):
    poste: str
    entreprise: Optional[str] = None
    duree: Optional[str] = None
    description: Optional[str] = None


class CVDataSchema(BaseModel):
    nom: str
    email: Optional[str] = None
    telephone: Optional[str] = None
    localisation: Optional[str] = None
    profil: Optional[str] = None
    experience_years: int = PydanticField(
        default=0,
        description="Total d'années d'expériences professionnelles cumulées (nombre entier)",
    )
    competences: list[str]
    diplomes: list[str]
    certifications: list[str] = []
    langues: list[LangueItem]
    centres_interet: list[str] = []
    experiences: list[ExperienceItem]


# ---------------- STRUCTURED CV (dataclass legacy) ----------------


@dataclass(frozen=True)
class StructuredCV:
    nom: Optional[str] = None
    email: Optional[str] = None
    telephone: Optional[str] = None
    localisation: Optional[str] = None
    profil: Optional[str] = None
    competences: list[str] = field(default_factory=list)
    experience_years: Optional[int] = None
    diplomes: list[str] = field(default_factory=list)
    certifications: list[str] = field(default_factory=list)
    langues: list[dict[str, str]] = field(default_factory=list)
    centres_interet: list[str] = field(default_factory=list)
    experiences: list[str] = field(default_factory=list)


# ---------------- PROMPT GEMINI STRUCTURED ----------------


GEMINI_EXTRACTION_PROMPT = """\
Tu es un parser de CV expert spécialisé dans l'extraction de données RH.

Consignes d'Extraction Strictes :

Purity du Texte : Supprime tous les caractères de mise en forme Markdown (**, *, _), puces et émojis.

Types de Données :

- nom : Nom et prénom du candidat uniquement.
- email : Adresse email valide.
- telephone : Numéro au format international.
- localisation : Ville et/ou Pays de résidence uniquement (NE PAS confondre avec les secteurs d'activité ou entreprises).
- competences : Liste explicite des compétences techniques, logiciels et hard skills.
- diplomes : Tableau de chaînes décrivant les diplômes (Intitulé + Établissement + Année). Interdiction stricte de placer des diplômes dans le champ langues.
- langues : Tableau d'objets avec la langue et son niveau séparé (ex: {"langue": "Français", "niveau": "Courant"}). Ne mets QUE des langues parlées/écrites dans ce tableau.
- experiences : Tableau d'objets détaillant les postes occupés (poste, entreprise, duree, description).
- experience_years : Un nombre entier (Integer) représentant le total réel des années d'expérience professionnelle. Calcul précis : Somme uniquement la durée des postes occupés. Ne prends pas en compte l'année d'obtention du premier diplôme ou du CAP.

Format de Sortie Requis (JSON Strict uniquement, sans texte autour)."""


GEMINI_TEXT_EXTRACTION_PROMPT = """\
Tu es un parser de CV expert. Extrais les informations structurées du texte de CV ci-dessous.

Respecte strictement le schéma JSON attendu :
- nom : Nom et prénom du candidat
- email : Adresse email valide
- telephone : Numéro au format international
- localisation : Ville et/ou Pays de résidence
- competences : Liste des compétences techniques et hard skills
- diplomes : Liste des diplômes (Intitulé + Établissement + Année)
- langues : Liste d'objets avec "langue" et "niveau"
- experiences : Liste d'objets avec "poste", "entreprise", "duree", "description"
- experience_years : Nombre entier d'années d'expérience professionnelle cumulées
- profil : Résumé court du profil professionnel
- centres_interet : Centres d'intérêt

Texte du CV :
{}

JSON attendu (strict, sans texte autour) :"""


# ---------------- GEMINI STRUCTURED EXTRACTION (depuis PDF) ----------------


def _extract_cv_via_gemini_structured(pdf_path: Path, max_retries: int = 3) -> Optional[dict[str, Any]]:
    """Extraction structurée depuis un PDF via Gemini (images)."""
    try:
        import os
        import time
        import pdf2image
        from google import genai  # type: ignore[import]
        from google.genai import types  # type: ignore[import]

        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            logger.warning("GOOGLE_API_KEY non définie — Gemini structuré indisponible.")
            return None

        if not pdf_path.exists():
            logger.warning("PDF non trouvé: %s", pdf_path)
            return None

        client = genai.Client(api_key=api_key)
        model = "gemini-3.5-flash"

        images = pdf2image.convert_from_path(str(pdf_path), dpi=200)
        logger.info("Gemini structured : %d page(s) converties depuis %s", len(images), pdf_path.name)

        contents: list[Any] = [GEMINI_EXTRACTION_PROMPT]

        for img in images:
            import io
            img_bytes = io.BytesIO()
            img.save(img_bytes, format="PNG")
            img_bytes.seek(0)
            contents.append(types.Part.from_bytes(data=img_bytes.getvalue(), mime_type="image/png"))

        generate_content_config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=CVDataSchema,
            temperature=0.1,
        )

        # API Chat recommandée par le SDK google-genai : `Chat.send_message`
        # au lieu de `Models.generate_content` (le warning AFC
        # « Direct use of automatic function calling ... is not recommended »
        # disparaît). Session one-shot = historique vide = comportement
        # identique à generate_content, avec retry par session propre.
        chat = client.chats.create(
            model=model,
            config=generate_content_config,
        )

        last_error: Optional[Exception] = None
        for attempt in range(max_retries):
            try:
                response = chat.send_message(contents)

                if response.parsed is not None:
                    parsed: CVDataSchema = response.parsed
                    data = parsed.model_dump()
                    logger.info(
                        "Gemini structuré réussi pour %s : %s (%d compétences, %d expériences, %d langues)",
                        pdf_path.name,
                        data.get("nom", "?"),
                        len(data.get("competences", [])),
                        len(data.get("experiences", [])),
                        len(data.get("langues", [])),
                    )
                    return data
                else:
                    raw_text = response.text or ""
                    if raw_text.strip():
                        try:
                            data = json.loads(raw_text)
                            validated = CVDataSchema(**data)
                            logger.info(
                                "Gemini text fallback OK pour %s : %s",
                                pdf_path.name,
                                validated.nom,
                            )
                            return validated.model_dump()
                        except (json.JSONDecodeError, pydantic.ValidationError) as parse_err:
                            logger.warning(
                                "Gemini text fallback échoué: %s", str(parse_err)[:150],
                            )
                            last_error = parse_err
                            continue

            except Exception as e:
                last_error = e
                error_str = str(e)
                if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                    wait = 2 ** attempt * 5
                    logger.warning(
                        "Gemini rate limit (429), tentative %d/%d, attente %ds",
                        attempt + 1, max_retries, wait,
                    )
                    time.sleep(wait)
                else:
                    logger.error(
                        "Gemini erreur %s: %s", pdf_path.name, error_str[:200],
                    )
                    break

        logger.error(
            "Gemini structuré échoué pour %s après %d tentatives",
            pdf_path.name, max_retries,
        )
        return None

    except ImportError as e:
        logger.warning("Import manquant pour Gemini structuré: %s", str(e))
        return None
    except Exception as e:
        logger.error("Erreur Gemini structuré %s: %s", pdf_path.name, str(e)[:200])
        return None


# ---------------- EXTRACTION STRUCTURÉE DEPUIS TEXTE BRUT (sans PDF) ----------------


async def extract_structured_cv_from_text(cv_text: str, max_retries: int = 3) -> StructuredCV:
    """
    Extrait les données structurées d'un CV à partir de son texte brut via Gemini.

    Utilise Gemini avec response_schema Pydantic pour obtenir un JSON structuré.
    Fallback : parsing heuristique simple si Gemini est indisponible.

    Retourne un StructuredCV (toujours, même si partiel).
    """
    if not cv_text or not cv_text.strip():
        logger.warning("extract_structured_cv_from_text: cv_text vide, retour StructuredCV vide")
        return StructuredCV()

    try:
        import os
        import time
        from google import genai  # type: ignore[import]
        from google.genai import types  # type: ignore[import]

        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            logger.warning("GOOGLE_API_KEY non définie — fallback extraction simple.")
            return _fallback_extract_from_text(cv_text)

        client = genai.Client(api_key=api_key)
        model = "gemini-3.6-flash"

        prompt = GEMINI_TEXT_EXTRACTION_PROMPT.replace("{}", cv_text[:15000], 1)  # limite 15k chars, safe replace

        generate_content_config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=CVDataSchema,
            temperature=0.1,
        )

        # API Chat recommandée par le SDK google-genai (`Chat.send_message`
        # au lieu de `Models.generate_content`) — supprime le warning AFC
        # « Direct use of automatic function calling ... is not recommended »
        # des logs. Session one-shot = historique vide = appel équivalent.
        chat = client.chats.create(
            model=model,
            config=generate_content_config,
        )

        for attempt in range(max_retries):
            try:
                response = chat.send_message(prompt)

                if response.parsed is not None:
                    parsed: CVDataSchema = response.parsed
                    data = parsed.model_dump()
                    logger.info(
                        "Gemini text structuré réussi: %s (%d compétences, %d expériences)",
                        data.get("nom", "?"),
                        len(data.get("competences", [])),
                        len(data.get("experiences", [])),
                    )
                    return _gemini_data_to_structured(data)

                raw_text = response.text or ""
                if raw_text.strip():
                    try:
                        data = json.loads(raw_text)
                        validated = CVDataSchema(**data)
                        return _gemini_data_to_structured(validated.model_dump())
                    except (json.JSONDecodeError, pydantic.ValidationError):
                        if attempt < max_retries - 1:
                            continue
                        break

            except Exception as e:
                error_str = str(e)
                if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                    wait = 2 ** attempt * 5
                    logger.warning("Gemini rate limit, tentative %d/%d, attente %ds", attempt + 1, max_retries, wait)
                    time.sleep(wait)
                else:
                    logger.error("Gemini text extraction error: %s", error_str[:200])
                    if attempt < max_retries - 1:
                        continue
                    break

    except ImportError as e:
        logger.warning("Import manquant pour Gemini: %s", str(e))

    logger.warning("Gemini indisponible, fallback extraction heuristique")
    return _fallback_extract_from_text(cv_text)


def _gemini_data_to_structured(data: dict[str, Any]) -> StructuredCV:
    """Convertit les données Gemini en StructuredCV legacy."""
    experiences_text: list[str] = []
    for exp in data.get("experiences", []):
        parts = []
        if exp.get("poste"):
            parts.append(f"Poste : {exp['poste']}")
        if exp.get("entreprise"):
            parts.append(f"Entreprise : {exp['entreprise']}")
        if exp.get("duree"):
            parts.append(f"Durée : {exp['duree']}")
        if exp.get("description"):
            parts.append(f"Description : {exp['description']}")
        if parts:
            experiences_text.append("\n".join(parts))

    langues_legacy: list[dict[str, str]] = [
        {"langue": l["langue"], "niveau": l.get("niveau", "")}
        for l in data.get("langues", [])
    ]

    return StructuredCV(
        nom=data.get("nom"),
        email=data.get("email"),
        telephone=data.get("telephone"),
        localisation=data.get("localisation"),
        profil=data.get("profil"),
        competences=data.get("competences", []),
        experience_years=data.get("experience_years"),
        diplomes=data.get("diplomes", []),
        certifications=data.get("certifications", []),
        langues=langues_legacy,
        centres_interet=data.get("centres_interet", []),
        experiences=experiences_text,
    )


def _fallback_extract_from_text(cv_text: str) -> StructuredCV:
    """
    Extraction heuristique simple (fallback si Gemini indisponible).

    Extrait nom, email, compétences de base depuis le texte brut.
    """
    nom: Optional[str] = None
    email: Optional[str] = None
    competences: list[str] = []
    experiences: list[str] = []

    # Email
    email_match = re.search(r'[\w.+-]+@[\w-]+\.[\w.-]+', cv_text)
    if email_match:
        email = email_match.group(0)

    # Nom : première ligne non vide
    lines = [l.strip() for l in cv_text.split('\n') if l.strip()]
    if lines:
        nom = lines[0]

    # Compétences : sections "Compétences" ou "Skills"
    in_skills = False
    for line in lines:
        lower = line.lower()
        if any(kw in lower for kw in ['compétences', 'skills', 'compétences clés']):
            in_skills = True
            continue
        if in_skills:
            if any(kw in lower for kw in ['expérience', 'formation', 'diplôme', 'langue']):
                in_skills = False
                continue
            # Split sur les séparateurs courants
            for sep in [',', '|', '•', '-']:
                if sep in line:
                    skills = [s.strip() for s in line.split(sep) if s.strip()]
                    competences.extend(skills)
                    break
            else:
                competences.append(line)

    # Expériences : sections "Expérience"
    in_exp = False
    for line in lines:
        lower = line.lower()
        if any(kw in lower for kw in ['expérience', 'expériences professionnelles']):
            in_exp = True
            continue
        if in_exp:
            if any(kw in lower for kw in ['formation', 'diplôme', 'compétence', 'langue']):
                in_exp = False
                continue
            experiences.append(line)

    return StructuredCV(
        nom=nom,
        email=email,
        competences=list(set(competences)),
        experiences=experiences,
    )


# ---------------- TEXT EXTRACTION (pour RAG statique uniquement) ----------------


def _normalize_text(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_with_pymupdf(pdf_path: Path) -> str:
    """Extraction via PyMuPDF (fitz)."""
    try:
        import fitz
        doc = fitz.open(str(pdf_path))
        if len(doc) == 0:
            logger.warning("Le PDF %s semble vide.", pdf_path.name)
            doc.close()
            return ""
        pages_text: list[str] = [str(page.get_text("text") or "") for page in doc]
        doc.close()
        raw = "\n".join(pages_text)
        text = _normalize_text(raw)
        if text:
            logger.info("PyMuPDF a extrait %d caractères: %s", len(text), pdf_path.name)
        else:
            logger.info("PyMuPDF n'a extrait aucun texte de %s (PDF probablement scanné)", pdf_path.name)
        return text
    except ImportError:
        logger.warning("PyMuPDF (fitz) non installé.")
        return ""
    except Exception as e:
        logger.error("PyMuPDF a échoué sur %s: %s", pdf_path.name, str(e))
        return ""


def _extract_with_pdfminer(pdf_path: Path) -> str:
    """Fallback extraction via pdfminer.six."""
    try:
        from pdfminer.high_level import extract_text  # type: ignore[import-untyped]
        text: str = extract_text(str(pdf_path))
        if text:
            text = _normalize_text(text)
            logger.info("pdfminer a extrait %d caractères: %s", len(text), pdf_path.name)
        else:
            logger.info("pdfminer n'a extrait aucun texte de %s", pdf_path.name)
        return text
    except ImportError:
        logger.warning("pdfminer.six non installé — fallback indisponible.")
        return ""
    except Exception as e:
        logger.error("pdfminer a échoué sur %s: %s", pdf_path.name, str(e))
        return ""


def extract_text_from_pdf(pdf_path: Path) -> str:
    """
    Extrait le texte brut d'un PDF — pour le RAG statique (load_interview_context).

    N'utilise PAS Gemini. Pour l'extraction structurée, utiliser process_pdf_cv().

    Stratégie : PyMuPDF > pdfminer.
    Retourne "" si tous les moteurs échouent.
    """
    if not pdf_path.exists():
        logger.warning("PDF non trouvé: %s", str(pdf_path))
        return ""

    text = _extract_with_pymupdf(pdf_path)
    if text:
        return text

    text = _extract_with_pdfminer(pdf_path)
    if text:
        logger.info("Fallback pdfminer réussi pour %s", pdf_path.name)
        return text

    logger.error("Aucun moteur n'a pu extraire de texte du PDF: %s", pdf_path.name)
    return ""


# ---------------- FONCTION PRINCIPALE (Chemin unique : Gemini structured) ----------------


async def process_pdf_cv(pdf_path: Path) -> tuple[str, StructuredCV]:
    """
    Point d'entrée principal pour le traitement d'un CV PDF.

    **Chemin unique** : Gemini structured output avec response_schema Pydantic.
    Aucun fallback regex — les extractions heuristiques produisent des données
    polluées (diplômes dans langues, localisations aberrantes).

    Si Gemini est indisponible (pas de clé API, erreur), le CV n'est pas structuré
    et une ValueError est levée pour éviter la pollution MongoDB.

    Retourne (texte_brut_propre, cv_structuré).
    """
    if not pdf_path.exists():
        raise ValueError(f"PDF non trouvé: {pdf_path}")

    # ── Étape 1 : Gemini structured output (SEUL chemin) ────────────
    gemini_data = _extract_cv_via_gemini_structured(pdf_path)
    if gemini_data is None:
        raise ValueError(
            f"Impossible de structurer le CV: {pdf_path}\n"
            f"Gemini structuré n'a pas répondu après plusieurs tentatives.\n"
            f"Vérifiez que GOOGLE_API_KEY est définie dans .env et que "
            f"le modèle gemini-3.6-flash est accessible."
        )

    # Texte brut = représentation JSON propre du CV (pas de pollutions)
    cv_text = json.dumps(gemini_data, ensure_ascii=False, indent=2)

    structured = _gemini_data_to_structured(gemini_data)

    # Log de validation : les champs sensibles doivent être propres
    if structured.langues:
        for l in structured.langues:
            if any(kw in l["langue"].lower() for kw in ["licence", "master", "bac", "diplôme"]):
                logger.warning("Pollution détectée dans langues! Nettoyage Gemini insuffisant.")

    logger.info(
        "CV structuré via Gemini: %s (%d compétences, %d expériences, %d langues, %d diplômes)",
        structured.nom or "?",
        len(structured.competences),
        len(structured.experiences),
        len(structured.langues),
        len(structured.diplomes),
    )
    return cv_text, structured

"""
Prompts Gemini de l'agent de sourcing.

Extraits de l'ancien ``app/agents/sourcing_agent.py`` : instructions
utilisées pour l'extraction structurée d'un CV PDF (OCR) et d'un CV depuis
son texte brut.
"""

from __future__ import annotations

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


__all__ = [
    "GEMINI_EXTRACTION_PROMPT",
    "GEMINI_TEXT_EXTRACTION_PROMPT",
]

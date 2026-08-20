# SmartRecrut AI — Architecture Multi-Agents (LiveKit + LangGraph + MongoDB + Redis + ChromaDB)

## Résumé

Agent de recrutement IA **100% asynchrone** avec pipeline vocal LiveKit (STT → LLM → TTS), **injection contextuelle dynamique** (MongoDB + ChromaDB → LLM), évaluation automatique des entretiens par **RAG Few-Shot** (base de benchmarks ChromaDB + LLM), **Pipeline 1 de Sourcing & Matching Sémantique** (parsing NLP + embeddings ChromaDB), et **Orchestration multi-agents LangGraph** (sourcing → matching → LiveKit → évaluation RAG Few-Shot).

Le pipeline **reste actif tant que tous les candidats shortlistés n'ont pas terminé leur entretien avec l'agent recruteur et n'ont pas été évalués** : dès qu'un candidat raccroche, son statut passe de `READY_FOR_INTERVIEW` à `INTERVIEW_COMPLETED`, puis à `EVALUATED` lorsque le rapport est généré et téléchargeable via le bouton "Rapport" de la shortlist.

L'architecture repose sur des micro-services Docker interconnectés :
- **Worker LiveKit** : agent vocal (Professeur Penpen) qui ouvre la conversation en saluant le candidat, puise la fiche de poste depuis MongoDB et évalue le candidat dessus
- **MongoDB** : stockage persistant (candidats, évaluations, shortlists, fiches de poste)
- **Redis** : mémoire texte d'entretien + état de session (reprise après coupure)
- **ChromaDB** : base vectorielle pour le matching sémantique CV ↔ JD + score cosinus par candidat
- **API FastAPI** (port 8000) : consultation + pipeline sourcing/matching
- **Orchestrator API** (port 8081) : pipeline LangGraph, SSE streaming, interruption, rapports RH, liste candidats
- **Token Server** (port 8001) : jetons LiveKit + interface web candidat
- **Sentence-Transformers** : modèle `all-MiniLM-L6-v2` pour les embeddings (CPU-only)
- **Frontend React** (port 5173) : interface utilisateur moderne avec Vite, Tailwind CSS, police Lato et FontAwesome

---

## Migrations majeures (v2.0.0)

### Migration PostgreSQL → MongoDB
- **Suppression** de `sqlalchemy`, `asyncpg`, `greenlet`, `psycopg2`
- **Ajout** de `motor>=3.3.0` (driver MongoDB asynchrone officiel)
- Tous les dossiers `postgres/`, `app/postgres/`, et fichiers `init.sql` supprimés
- Le service `postgres` dans `docker-compose.yml` remplacé par `mongodb:6.0`
- Variable d'environnement : `DATABASE_URL` → `MONGODB_URI`

### Modélisation orientée documents (NoSQL)
Les évaluations sont des **sous-documents** directement imbriqués dans le document `Candidat` — plus de jointures SQL.

```json
{
  "_id": ObjectId("..."),
  "uuid": "a1b2c3d4-...",
  "nom": "Jean Dupont",
  "email": "jean@email.com",
  "telephone": "+237 6 99 88 77 66",
  "cv_url": "cv_jean.pdf",
  "competences": ["Python", "Docker", "FastAPI"],
  "profil": "Développeur MERN évoluant vers data engineering...",
  "experience_years": 3,
  "diplomes": ["Master en Informatique - Université de Douala"],
  "certifications": ["AWS Cloud Practitioner", "Google Data Analytics"],
  "langues": [{"langue": "Français", "niveau": "Avancé"}, {"langue": "Anglais", "niveau": "Professionnel"}],
  "centres_interet": ["Football", "Lecture", "IA Générative"],
  "localisation": "Douala, Cameroun",
  "experiences": ["Data Analyst Junior | Entreprise XYZ | 2022-2024"],
  "created_at": ISODate("..."),
  "decision_status": "READY_FOR_INTERVIEW",
  "matching_score": 0.872,
  "livekit_room": "recrut-a1b2c3-interview",
  "interview_token": "...",
  "evaluations": [...]
}
```

Tous les champs extraits par **Gemini OCR** (`profil`, `experience_years`, `diplomes`, `certifications`, `langues`, `centres_interet`, `localisation`, `experiences`) sont désormais **intégralement persistés** dans MongoDB — aucune donnée extraite n'est perdue.

---

## Pipeline 1 : Sourcing & Matching Sémantique

| Composant | Fichier | Rôle |
|---|---|---|
| **Sourcing Agent** | `app/agents/sourcing_agent.py` | Extraction PDF (Gemini OCR → PyMuPDF → pdfminer), structuration NLP (regex), parsing compétences/email/diplômes/expériences |
| **Matching Agent** | `app/agents/matching_agent.py` | Embedding via `all-MiniLM-L6-v2`, requête ChromaDB cosinus, enrichissement MongoDB |
| **Pipeline orchestrateur** | `app/application/sourcing_matching/pipeline.py` | Flux complet : sourcing → embedding → matching → shortlist MongoDB |
| **Vector DB config** | `app/config/vector_db.py` | Client ChromaDB (cloud HTTP ou local persistent), collection `cv_embeddings` |

### Formule du score hybride de matching (v2.2.0)

Le score final d'adéquation d'un candidat est **100% dynamique** : il ne repose sur aucune valeur fixe, aucun recalibrage min-max, aucun cache. Il combine deux sous-scores :

```
S_final = W_vector × S_vec + W_skills × S_skills
```

| Symbole | Définition | Valeur |
|---|---|---|
| `S_vec` | Similarité **cosinus brute** entre l'embedding du profil CV et celui du profil JD | `cos(θ) ∈ [0, 1]` |
| `S_skills` | Précision de couverture des compétences requises | `|Compétences requises ∩ Compétences candidat| / |Compétences requises|` |
| `W_vector` | Poids de la composante sémantique vectorielle | `0.7` |
| `W_skills` | Poids de la composante compétences | `0.3` |
| `S_final` | Score final retenu pour la shortlist (`matching_score`) | `S_final ∈ [0, 1]` |

**Calcul du cosinus brut** (`S_vec`) — embeddings produits par le modèle `all-MiniLM-L6-v2` (384 dimensions) sur les profils textuels concentrés (`build_matching_profile` / `build_jd_profile_from_text`) :

```
                  CV⃗ · JD⃗
S_vec = cos(θ) = ───────────
                 ‖CV⃗‖ × ‖JD⃗‖
```

**Calcul de la précision des compétences** (`S_skills`) — pour chaque compétence requise par la fiche de poste, on vérifie si le candidat la possède (comparaison normalisée : minuscules, suppression des parenthèses) :

```
                |Compétences requises ∩ Compétences candidat|
S_skills = ───────────────────────────────────────────────────
                        |Compétences requises|
```

> Choix de la précision plutôt que l'indice de Jaccard (`|intersection| / |union|`) : le Jaccard pénalisait doublement les CVs riches en compétences hors périmètre (dénominateur `|union|` gonflé) et retombait très souvent à 0.0. Combiné à l'ancien recalibrage min-max (voir correctif ci-dessous), il produisait un score constant.

#### Exemple numérique concret

Soit une fiche de poste « Data Scientist » exigeant : `{Python, SQL, Machine Learning, NLP, Docker}` (5 compétences requises).

| Candidat | `S_vec` (cosinus brut) | Compétences candidat | `S_skills` | `S_final = 0.7·S_vec + 0.3·S_skills` |
|---|---|---|---|---|
| A — profil très proche | 0.62 | Python, SQL, ML, NLP, Docker (5/5) | 1.0 | `0.7×0.62 + 0.3×1.0 = 0.734` ✅ shortlisté |
| B — profil moyen | 0.55 | Python, SQL (2/5) | 0.4 | `0.7×0.55 + 0.3×0.4 = 0.505` ❌ rejeté |
| C — profil faible | 0.45 | Excel (0/5) | 0.0 | `0.7×0.45 + 0.3×0.0 = 0.315` ❌ rejeté |
| D — skills parfaits, cosinus moyen | 0.50 | Python, SQL (2/2 exigées si JD exige 2) | 1.0 | `0.7×0.50 + 0.3×1.0 = 0.650` ✅ shortlisté |

**Interprétation managériale** : le cosinus mesure la **proximité sémantique globale** des profils textuels ; la précision compétences mesure la **couverture des exigences formalisées** de la fiche de poste. Un candidat qui possède toutes les compétences requises compense un cosinus moyen (cas D) ; un candidat très proche sémantiquement mais sans les compétences explicites ne passe pas le seuil (cas C).

#### Correctif v2.2.0 — pourquoi le score était bloqué à 0.60 % pour tous les candidats

Le bug observé (« tous les candidats shortlistés affichent 60 % ») n'était **pas** un fallback dans un bloc `except` mais la combinaison de deux mécanismes :

1. **Recalibrage min-max saturant** : l'ancien code projetait le cosinus brut de `[0.15, 0.65] → [0, 1]` et **saturait tout cosinus ≥ 0.65 à 1.0**. Or, le cosinus brut typique d'un matching CV↔JD inter-domaine avec `all-MiniLM-L6-v2` se situe justement dans `[0.40, 0.65]` : tous les bons candidats recevaient `S_vec = 1.0`.
2. **Jaccard à 0** : `|intersection| / |union|` s'effondrait à `0.0` dès que le CV contenait des compétences hors périmètre (dénominateur gonflé) ou que l'extraction des compétences de la fiche de poste n'était pas alignée textuellement.

Résultat : `S_final = 0.6 × 1.0 + 0.4 × 0.0 = 0.60` pour **chaque** candidat shortlisté — exactement le seuil donc, d'où l'affichage systématique de 60 %. Le correctif supprime le bornage min-max (utilisation du cosinus brut), remplace le Jaccard par la précision et ajuste les poids à `0.7 / 0.3`. Chaque exécution du pipeline recalcule les scores : aucun cache statique, la valeur est réécrite dans MongoDB (`matching_score`) et la collection `shortlists` (`score_cosinus`) à chaque run.

### OCR via Google Gemini Vision API pour PDFs scannés

L'extraction de texte des PDFs suit une stratégie à plusieurs niveaux :

1. **Gemini structured output** (`google-genai` via `gemini-3.5-flash`) — **chemin unique** pour la structuration des CV : `_extract_cv_via_gemini_structured()` convertit chaque page en image (via `pdf2image` à 200 DPI) et demande un JSON conforme au schéma Pydantic `CVDataSchema`. Gratuit, très précis, support français/anglais.
2. **PyMuPDF** — fallback : extraction du texte sélectionnable pour les PDFs textuels.
3. **pdfminer.six** — dernier fallback pour PDFs textuels complexes.

#### Gestion des quotas et rate-limiting

Les appels Gemini intègrent un **retry avec backoff exponentiel** sur les erreurs 429 (`RESOURCE_EXHAUSTED`) — attente `2^tentative × 5s` pour le sourcing, délai `retryDelay` retourné par Google pour l'évaluation (borné à 65 s). Les appels passent par l'**API Chat one-shot** (`client.chats.create(...).send_message(...)`) conformément à la recommandation du SDK `google-genai` (évite le warning « Direct use of automatic function calling (AFC) in Models.generate_content is not recommended »).

Si Gemini échoue après 3 tentatives, le système passe automatiquement aux fallbacks PyMuPDF/pdfminer.

**Configuration requise :** Une clé `GOOGLE_API_KEY` doit être définie dans `.env`.

---

## Évaluation des entretiens — RAG Few-Shot (v2.0.0)

Le système **n'entraîne aucun modèle de Machine Learning**. L'évaluation repose sur un **RAG Few-Shot** : une base de connaissances de scénarios d'entretien étalonnés (`data/benchmarks/eval_benchmarks.json`) est indexée dans ChromaDB et sert de référence d'étalonnage au LLM.

### Principe

Pour chaque échange Question/Réponse d'un entretien, l'agent d'évaluation :
1. cherche les **k scénarios étalonnés les plus similaires** dans ChromaDB (collection `eval_benchmarks`) ;
2. si la similarité dépasse un **seuil configurable** (défaut `0.80`), injecte ces cas dans le prompt du LLM comme **exemples Few-Shot** (RAG) ;
3. si aucun cas n'est assez pertinent, **n'injecte aucun contexte** — le LLM évalue alors à partir de ses connaissances générales (le système ne bloque jamais) ;
4. le LLM attribue les **6 scores** (pertinence, clarté, cohérence, maîtrise technique, soft skills, argumentation) + une **justification détaillée** ;
5. toutes les évaluations individuelles sont ensuite **agrégées** en une évaluation globale du candidat.

### Structure d'un scénario étalonné

Chaque cas du fichier `data/benchmarks/eval_benchmarks.json` :

| Champ | Description | Exemple |
|---|---|---|
| `id` | Identifiant unique | `scenario_4374` |
| `domaine` | Secteur professionnel | `Gestion de projet` |
| `question` | Question du recruteur | « Quel est le rôle du Scrum Master ? » |
| `reponse_candidat` | Réponse du candidat | Texte de référence |
| `scores` | Scores d'évaluation (pertinence, clarté, cohérence, maîtrise technique, soft skills, capacité d'argumentation) | `{ "pertinence": 6.8, ... }` |
| `justification` | Justification des scores | Texte explicatif |

### Pipeline d'indexation

| Étape | Détail |
|---|---|
| 1. Construction du document | `Recruteur : <Question>\nCandidat : <Réponse>` — la question et la réponse sont concaténées |
| 2. Métadonnées | Les 6 scores + la justification sont stockés dans les **métadonnées** du document ChromaDB |
| 3. Embedding | Vectorisation **uniquement du contenu textuel** (question + réponse) via `all-MiniLM-L6-v2`, vecteurs normalisés |
| 4. Stockage | Collection ChromaDB **`eval_benchmarks`** |
| 5. Versionnage | Un hash SHA-256 du fichier source est stocké dans les métadonnées de la collection : si le fichier change, la collection est purgée et ré-indexée automatiquement |

### Recherche sémantique et seuil

| Paramètre | Variable d'environnement | Défaut |
|---|---|---|
| Nombre de cas (`k`) | `RAG_TOP_K` | `3` |
| Seuil de similarité | `RAG_SIMILARITY_THRESHOLD` | `0.80` |

- La similarité est une **similarité cosinus** dérivée de la distance L2 de ChromaDB sur des vecteurs normalisés (`similarity = 1 − d²/2`).
- Seuls les cas avec `similarity ≥ RAG_SIMILARITY_THRESHOLD` sont injectés dans le prompt.
- Si aucun cas ne dépasse le seuil, le `RagContext` est vide → le LLM évalue seul, sans référence.

### Architecture du code

| Fichier | Rôle |
|---|---|
| `app/services/eval_rag_service.py` | Chargement/versionnage des benchmarks, indexation ChromaDB, recherche sémantique, seuil, extraction des paires Q/R |
| `app/agents/evaluation_agent.py` | Prompt Few-Shot, appel LLM, parsing des 6 scores + justifications, agrégation finale, persistance MongoDB |
| `app/application/evaluation/runner.py` | Délégation « backward-compatible » vers `evaluate_interview()` |
| `app/infrastructure/providers/gemini_llm.py` | Fournisseur LLM Gemini (3.6 Flash) via le SDK `google-genai` — API Chat, retry sur quota 429 |
| `app/orchestration/graph.py` | Nœud `node_evaluation` du graphe |

#### Fournisseur LLM Gemini (`app/infrastructure/providers/gemini_llm.py`)

L'évaluation RAG Few-Shot (et la synthèse globale) passent par **Gemini 3.6 Flash** via le SDK officiel `google-genai`. Le module expose :

- `GeminiLLM.generate(*, system_prompt, user_prompt) -> str` — méthode unique, asynchrone
- `build_evaluation_llm() -> GeminiLLM` — fabrique du LLM d'évaluation

**API Chat (et non `Models.generate_content`)** : le SDK déconseille l'utilisation directe de `Models.generate_content` (« Direct use of automatic function calling (AFC) in Models.generate_content is not recommended. Instead, we recommend to use AFC in Chat.send_message »). Tous les appels créent donc une **session `Chat` one-shot** — `client.chats.create(model=..., config=...).send_message(...)` — avec historique vide, ce qui est strictement équivalent à un appel `generate_content` tout en suivant la recommandation officielle du SDK et en supprimant le warning des logs. Cette règle s'applique aussi aux appels Gemini du **sourcing agent** (`sourcing_agent.py`).

**Gestion du quota (429 RESOURCE_EXHAUSTED)** : chaque appel intègre un retry automatique qui attend le délai `retryDelay` retourné par Google (borné à 65 s) puis relance, jusqu'à `GEMINI_EVAL_MAX_RETRIES` fois. Sans cela, toutes les questions d'un entretien seraient marquées non évaluées en cas de pic de charge sur le free tier.

| Variable d'environnement | Défaut | Description |
|---|---|---|
| `GEMINI_EVAL_MODEL` | `gemini-3.5-flash` | Modèle utilisé pour l'évaluation RAG Few-Shot |
| `GEMINI_EVAL_TEMPERATURE` | `0.2` | Température basse pour une notation cohérente et reproductible |
| `GEMINI_EVAL_MAX_RETRIES` | `3` | Nombre de tentatives par appel en cas d'erreur 429 |

### Flux complet (transcription → rapport)

```
Transcription complète (Redis ou body API)
  → extract_qa_pairs() : découpe automatiquement en paires Question/Réponse
  → Pour chaque paire :
      build_rag_context_for_question() → recherche ChromaDB (k cas, seuil 0.80)
      → si similarité ≥ seuil : injection des cas Few-Shot dans le prompt LLM
      → sinon : aucun contexte RAG, LLM évalue sur connaissances générales
      → LLM → {6 scores, commentaire, forces, faiblesses} (JSON)
  → compute_averages() : moyennes par critère + moyenne générale
  → _generate_synthese() : synthèse globale LLM (forces/faiblesses, recommandation)
  → MongoDB : $push du rapport dans candidats.evaluations + decision_status=EVALUATED
```

---

## Rapport PDF d'évaluation (v2.2.0)

Une fois l'évaluation terminée (`decision_status = EVALUATED`), le recruteur peut télécharger en un clic un **rapport PDF structuré** généré à la volée par le backend. Le module ne lit jamais le PDF en base : il reconstruit un document de synthèse à partir du JSON d'évaluation du candidat.

### Module de génération (`app/utils/pdf_generator.py`)

| Composant | Rôle |
|---|---|
| `generate_candidate_pdf_report(report_json: dict) -> bytes` | Construit le PDF en mémoire (`io.BytesIO`) et retourne les octets — aucune écriture disque |
| `_sanitize_text(value) -> str` | Assainit le texte pour l'encodage WinAnsi (voir ci-dessous) |
| `SimpleDocTemplate` + `Platypus` | Mise en page letter, marges 36 pt, flux de « flowables » (`Paragraph`, `Table`, `HRFlowable`, `KeepTogether`) |

**Structure du rapport généré (5 sections) :**

1. **En-tête** — "SmartRecrut AI — Rapport d'Évaluation", identité candidat, email, score matching CV (%), moyenne entretien (/10), décision finale colorée et date ;
2. **Synthèse & justification** — la synthèse RAG Few-Shot du candidat + la justification de la décision (`decision_justification`) ;
3. **Tableau des notes métriques** — les 6 critères (pertinence, clarté, cohérence, maîtrise technique, soft skills, argumentation) disposés en 2 colonnes de 2 paires ;
4. **Forces / Faiblesses** — deux colonnes sur fonds vert (`#DCFCE7`) et rouge (`#FEE2E2`) ;
5. **Transcripteur question par question** — chaque échange `Question / Réponse / Analyse agent` groupé via `KeepTogether` pour ne jamais séparer une question de sa réponse entre deux pages.

**Charte graphique** (cohérente avec le dashboard) : bleu nuit `#1E3A8A` (titres/en-têtes), teal `#0D9488`, gris sombre `#1F2937` (texte), gris clair `#F3F4F6` (fonds), vert `#16A34A` / orange `#D97706` / rouge `#DC2626` selon la décision.

> **Cas particulier — encodage WinAnsi** : les polices standard de ReportLab (Helvetica) ne savent encoder que le jeu de caractères `cp1252`. Les réponses LLM contiennent fréquemment des émojis ou des symboles hors de ce jeu (ex. `😀`, `🚀`, tirets longs) qui faisaient planter `doc.build()` avec une `UnicodeEncodeError`. `_sanitize_text()` parcourt chaque caractère et remplace ceux non encodables par un équivalent lisible (`—` → `-`, `«` → `"`, `…` → `...`, sinon `?`).

### Route de téléchargement (`app/api/main.py`)

```
GET /candidats/{candidat_id}/pdf-report
→ 200 : application/pdf, Content-Disposition: attachment; filename="Rapport_Evaluation_{nom}.pdf"
→ 404 : candidat introuvable
→ 400 : aucune évaluation disponible (entretien non terminé)
→ 500 : échec de génération (exception loggée, jamais silencieuse)
```

**Implémentation :**
- **Résolution du candidat** : `resolve_candidat_doc()` (ObjectId, uuid, email, room LiveKit) — même mécanisme que l'évaluation ;
- **`_build_report_payload(doc)`** : helper factorisé qui extrait la dernière évaluation du tableau `evaluations`, reconstruit le détail question par question pour les **anciens rapports** (rétrocompatibilité via la transcription brute : `_build_evaluations_detail_from_transcript`), et masque les identifiants techniques des « candidats fantômes » (nom/email hexadécimaux remplacés par des valeurs neutres). Il est partagé par la route JSON `GET /reports/download/{candidat_id}` et la route PDF — **zéro duplication de logique métier** ;
- **Nom de fichier** : `Rapport_Evaluation_{nom}.pdf` (espaces remplacés par `_`) ;
- **Dépendance** : `reportlab>=4.0.0` déclarée dans `requirements.txt`.

**Branchement frontend** : le bouton « Rapport » de `CandidatesTable.jsx` ouvre désormais `${API_BASE}/candidats/{id}/pdf-report` (navigateur → téléchargement direct du PDF) au lieu de l'ancien JSON `/reports/download/{id}`.

---

## Orchestration multi-agents LangGraph (v2.0.0)

### Architecture du graphe

```
node_sourcing  (extraction PDF → MongoDB → ChromaDB)
       ↓
node_matching  (similarité cosinus CV ↔ JD)
       ↓
should_interview (routeur conditionnel)
    ↙                    ↘
node_prepare_interview   node_reject_candidate
  (LiveKit token)          (REJECTED_LOW_SCORE)
       ↓
node_evaluation
  (RAG Few-Shot → 6 scores)
       ↓
      END
```

### État partagé (`app/orchestration/state.py`)

Le `RecruitmentState` (TypedDict) transite à travers tous les nœuds :

| Champ | Type | Description |
|---|---|---|
| `candidat_id` | `Optional[str]` | UUID MongoDB du candidat |
| `email`, `nom` | `str` | Identité extraite du CV |
| `cv_text` | `str` | Texte brut du CV |
| `job_description` | `str` | Fiche de poste |
| `matching_score` | `float` | Score cosinus [0.0 – 1.0] |
| `is_shortlisted` | `bool` | `True` si score ≥ 0.60 |
| `room_name` | `Optional[str]` | Salle LiveKit générée |
| `livekit_token` | `Optional[str]` | Jeton JWT LiveKit |
| `interview_token` | `Optional[str]` | Jeton de session (alias) |
| `transcript` | `Optional[str]` | Transcription de l'entretien |
| `evaluation_scores` | `Optional[Dict[str, float]]` | 6 scores RAG Few-Shot |
| `decision_status` | `str` | `SOURCED`, `MATCHED`, `READY_FOR_INTERVIEW`, `REJECTED_LOW_SCORE`, `EVALUATED` |
| `error` | `Optional[str]` | Message d'erreur |

### Fonctions principales (`app/orchestration/graph.py`)

| Fonction | Type | Description |
|---|---|---|
| `node_sourcing(state)` | `async` | Parse le PDF, persist MongoDB (tous les champs StructuredCV) + ChromaDB |
| `node_matching(state)` | `async` | Calcule le score cosinus CV ↔ JD |
| `should_interview(state)` | synchrone | Routeur : shortlisté → entretien, sinon → rejet |
| `node_prepare_interview(state)` | `async` | Génère salle LiveKit + jeton JWT → `READY_FOR_INTERVIEW` |
| `node_reject_candidate(state)` | `async` | Marque `REJECTED_LOW_SCORE` dans MongoDB |
| `node_evaluation(state)` | `async` | Inférence RAG Few-Shot, persist rapport |
| `build_recruitment_graph()` | synchrone | Compile et retourne le `CompiledStateGraph` |
| `get_recruitment_graph()` | synchrone | Singleton thread-safe du graphe compilé |

### Seuil de shortlist

- `matching_score >= 0.60` → shortlisté → `READY_FOR_INTERVIEW`
- `matching_score < 0.60` → rejeté → `REJECTED_LOW_SCORE`

### Cycle de vie complet des statuts (pipeline actif jusqu'à l'évaluation finale)

Le pipeline **ne s'arrête plus après la shortlist** : il reste actif tant que tous les candidats shortlistés n'ont pas terminé leur entretien avec l'agent recruteur et n'ont pas été évalués.

```
SOURCED → MATCHED → READY_FOR_INTERVIEW → INTERVIEW_COMPLETED → EVALUATED
                        ↓                            ↓
                  (salon LiveKit)          (évaluation RAG Few-Shot)
                        ↓                            ↓
                  candidat raccroche     rapport généré + téléchargeable
```

| État | Signification | Déclencheur |
|---|---|---|
| `SOURCED` | CV parsé, stocké MongoDB + ChromaDB | Fin du nœud `node_sourcing` |
| `MATCHED` | Score de similarité calculé et **persisté en base** (`matching_score`) | Nœud `node_matching` ou Phase 2 du batch SSE |
| `READY_FOR_INTERVIEW` | Salle LiveKit prête, token généré ("Prêt pour entretien") | Nœud `node_prepare_interview` (score ≥ 0.60) |
| `INTERVIEW_COMPLETED` | Candidat a raccroché, évaluation déclenchée en arrière-plan | `POST /interview/end` |
| `EVALUATED` | Évaluation terminée, rapport généré ("Évalué") | `evaluate_interview()` persiste le rapport + `decision_status` |
| `REJECTED_LOW_SCORE` | Candidat non retenu | Nœud `node_reject_candidate` (score < 0.60) |

**Détails clés :**

- **Statut `EVALUATED`** : `evaluate_interview()` (RAG Few-Shot) persiste le rapport dans `candidats.evaluations` **et** passe `decision_status` à `EVALUATED`, ce qui rend le rapport téléchargeable via le bouton "Rapport" de la shortlist (`GET /reports/download/{candidat_id}`).
- **Pipeline considéré actif** : `any_pipeline_running()` retourne `true` tant qu'il existe des candidats en `READY_FOR_INTERVIEW` ou `INTERVIEW_COMPLETED`. Le bouton "Pipeline en cours..." du frontend reste donc actif jusqu'à l'évaluation du dernier candidat shortlisté (polling `GET /system/status` toutes les 5 s).
- **Persistance des scores** : `matching_score` est écrit dans le document candidat par `node_matching` (pipeline mono-CV) et par la Phase 2 du batch SSE. Le `GET /candidats` effectue en plus un **backfill** depuis la collection `shortlists` (`score_cosinus`) pour les anciens candidats afin de ne jamais afficher 0.0 %.
- **Résolution du candidat** : l'identifiant transporté dans le `room_name` LiveKit (`recrut-{préfixe}-interview`) est un ObjectId tronqué à 12 caractères ; la fonction `resolve_candidat_doc()` (dans `app/agents/evaluation_agent.py`) retrouve le vrai document par préfixe ObjectId, uuid, ou email — utilisée par `POST /interview/end` et le worker pour charger le bon contexte.
- **Garde anti-double évaluation** : les trois déclencheurs (`POST /interview/end`, le worker `_shutdown_agent`, `POST /orchestrator/evaluate-background`) partagent une même garde basée sur `decision_status == "EVALUATED"` ou `evaluation_status in ("in_progress", "done")`. Le déclencheur écrit `evaluation_status: "in_progress"` avant de lancer la tâche asynchrone ; `evaluate_interview()` le passe à `"done"` une fois le rapport persisté. Ainsi, quel que soit le chemin qui se déclenche en premier, l'évaluation n'est jamais lancée deux fois.
- **Évaluation découplée du cycle de vie LiveKit (correctif rapidité)** : le shutdown du worker n'exécute plus l'évaluation lourde (RAG + embeddings + N appels LLM) dans le processus vocal. Il envoie la transcription par HTTP fire-and-forget à **`POST /orchestrator/evaluate-background`** (thread daemon, timeout 10 s), qui la traite en tâche de fond dans le processus API — l'évaluation survit au teardown de la room LiveKit. URL configurable via `ORCHESTRATOR_URL` (défaut `http://localhost:8081` ; `http://orchestrator-api:8081` dans Docker).
- **Préchargement du modèle d'embeddings** : `prewarm()` charge `sentence-transformers/all-MiniLM-L6-v2` au démarrage du worker (et non à la fermeture du job), avant l'indexation des benchmarks RAG exécutée en arrière-plan.
- **Timeouts de shutdown LiveKit augmentés** : `drain_timeout=120`, `session_end_timeout=60`, `shutdown_process_timeout=90` dans `WorkerOptions` (champs du SDK `livekit-agents`).
- **Évaluation LLM parallélisée** : dans `evaluate_interview()`, les paires Q/R sont évaluées **en parallèle** avec un sémaphore `EVAL_CONCURRENCY` (défaut `3`) — l'ordre des résultats est préservé et le temps total d'une évaluation est réduit d'un facteur ~3.
- **Transcription rechargée depuis Redis** : le frontend du candidat (`LiveKitRoomWindow.jsx`) ne transporte pas la transcription (le STT tourne côté worker). `POST /interview/end` recharge donc automatiquement la conversation depuis Redis (`interview_memory:v1:{room_name}`) via le `livekit_room` stocké en base, avant de déclencher l'évaluation. Le champ `transcription` du body reste prioritaire s'il est rempli.

---

## Scan automatique des CVs (`app/config/auto_scan.py`)

Au démarrage du serveur, le système scanne automatiquement les dossiers `data/cvs/` et `data/job_description/` :

| Dossier | Extensions supportées |
|---|---|
| `data/cvs/` | `.pdf`, `.txt` |
| `data/job_description/` | `.txt`, `.pdf`, `.md` |

Les résultats sont mis en cache et accessibles via `GET /system/status`.  
Un endpoint `POST /system/refresh-scan` permet de forcer un nouveau scan à la demande.

---

## Configuration ChromaDB (Cloud ou Local)

Le fichier `app/config/vector_db.py` supporte deux modes de connexion à ChromaDB :

### Mode Cloud (HTTP)
Utilisé lorsque `CHROMA_HOST` est défini dans l'environnement :
```python
client = chromadb.HttpClient(
    host=CHROMA_HOST,
    port=443,
    ssl=True,
    headers={"X-Chroma-Token": CHROMA_API_KEY},
    tenant=CHROMA_TENANT,
    database=CHROMA_DATABASE,
)
```

### Mode Local (PersistentClient)
Fallback automatique quand `CHROMA_HOST` n'est pas défini :
```python
client = chromadb.PersistentClient(path="./data/chroma_db")
```

### Variables d'environnement ChromaDB

| Variable | Obligatoire | Description |
|---|---|---|
| `CHROMA_HOST` | Oui (cloud) | Hôte du serveur ChromaDB (ex: `api.trychroma.com`) |
| `CHROMA_API_KEY` | Oui (cloud) | Token d'authentification |
| `CHROMA_TENANT` | Oui (cloud) | Tenant ID ChromaDB |
| `CHROMA_DATABASE` | Oui (cloud) | Nom de la base de données |
| `CHROMA_PERSIST_DIR` | Non (local) | Répertoire de persistance (défaut: `./data/chroma_db`) |
| `CHROMA_BATCH_SIZE` | Non | Taille des lots d'insertion dans ChromaDB Cloud (défaut: `250` ; limite serveur ~300 par requête `add()`/`upsert()`) |

---

## Endpoints API (v2.1.0)

### Consultation MongoDB

| Méthode | Endpoint | Description |
|---|---|---|
| `GET` | `/candidats` | Liste tous les candidats (limité à 100) |
| `GET` | `/candidats/{id}` | Détail d'un candidat par son ObjectId |
| `GET` | `/candidats/{id}/evaluations` | Toutes les évaluations d'un candidat (6 scores) |

### Sourcing & Matching

| Méthode | Endpoint | Description |
|---|---|---|
| `POST` | `/sourcing/process-cv` | Upload PDF CV → parsing → MongoDB (tous les champs) + embedding ChromaDB |
| `POST` | `/sourcing/match` | Texte JD → shortlist triée par score cosinus |

### Orchestrateur LangGraph

| Méthode | Endpoint | Description |
|---|---|---|
| `GET` | `/system/status` | État du système (CVs détectés, JD, MongoDB, pipeline running) |
| `POST` | `/system/refresh-scan` | Force un nouveau scan des dossiers `data/` |
| `POST` | `/orchestrator/run-pipeline` | Pipeline complet mono-CV (upload PDF + JD) |
| `POST` | `/orchestrator/run-stream` | **Flux SSE** : exécute sourcing → matching → LiveKit pour tous les CVs scannés automatiquement |
| `POST` | `/orchestrator/interrupt` | **Arrêt d'urgence** du pipeline en cours |
| `POST` | `/orchestrator/evaluate-transcript` | Évalue une transcription d'entretien via RAG Few-Shot |
| `POST` | `/orchestrator/evaluate-background` | Déclenche l'évaluation RAG Few-Shot **en arrière-plan** dans le processus API — appelé par le shutdown du worker LiveKit (fire-and-forget) |

### Entretien vocal

| Méthode | Endpoint | Description |
|---|---|---|
| `GET` | `/interview/validate/{token}` | Valide un token d'entretien et retourne les infos candidat |
| `POST` | `/interview/end` | Notifie la fin d'un entretien, déclenche l'évaluation RAG Few-Shot |

### Rapports RH

| Méthode | Endpoint | Description |
|---|---|---|
| `GET` | `/reports/candidat/{candidat_id}` | Rapport RH complet : profil + évaluations + décision |
| `POST` | `/reports/{evaluation_id}/decision` | Enregistre la décision RH (Validé / Rejeté / En attente) |
| `GET` | `/reports/download/{candidat_id}` | Télécharge le rapport RH au format JSON |
| `GET` | `/candidats/{candidat_id}/pdf-report` | Génère **à la volée** le rapport PDF d'évaluation (application/pdf, téléchargeable) — utilisé par le bouton « Rapport » du dashboard |

> Détail de l'implémentation PDF : voir la section **« Rapport PDF d'évaluation (v2.2.0) »** ci-dessous.

### Exemple de flux SSE

```
event: start
data: {"total_cvs":2,"cv_files":["cv.pdf","cv.txt"],"job_description":"job_description.txt"}

event: node_sourcing
data: {"status":"running","cv":"cv.pdf"}

event: node_sourcing
data: {"status":"completed","candidat_id":"abc123","nom":"Jean","email":"jean@email.com","cv":"cv.pdf"}

event: node_matching
data: {"status":"running","candidat_id":"abc123"}

event: node_matching
data: {"status":"shortlisted","candidat_id":"abc123","matching_score":0.872,"is_shortlisted":true,
       "room_name":"recrut-abc123-interview","livekit_token":"...","interview_token":"...",
       "decision_status":"READY_FOR_INTERVIEW"}

event: awaiting_interviews
data: {"status":"awaiting","total_shortlisted":2,"message":"Candidats shortlistés. En attente de leur entretien avec l'agent recruteur."}

event: complete
data: {"status":"completed"}
```

> L'event `awaiting_interviews` est émis **avant** `complete` dès qu'au moins un candidat est shortlisté. Il signale au frontend que le pipeline batch est terminé mais que le **pipeline global reste actif** : les candidats doivent encore passer leur entretien et être évalués.

### CORS

Configuré pour `http://localhost:5173` (frontend React).

---

## Frontend React (v3.2.0)

### Stack technique

| Technologie | Version | Rôle |
|---|---|---|
| **React** | 19+ | Bibliothèque UI |
| **Vite** | 8+ | Bundler / dev server |
| **Tailwind CSS** | 4+ | Framework CSS utilitaire |
| **Lato** | Google Fonts | Police principale (300/400/700/900) |
| **FontAwesome** | 6.7+ (CDN) | Icônes (fas, far) |

### Architecture des composants

```
App.jsx
├── SystemStatus.jsx         ← Panneau de Contrôle
├── LangGraphVisualizer.jsx  ← Suivi du Graphe (SSE temps réel)
├── CandidatesTable.jsx      ← Shortlist & Actions
└── LiveKitRoomWindow.jsx    ← Salon d'Entretien (popup, route /room)
```

### 1. SystemStatus.jsx — Panneau de Contrôle

**Rôle :** Affiche l'état du système et permet de lancer/interrompre le pipeline.

| Fonctionnalité | Détail |
|---|---|
| **Métriques** | Nombre de CVs détectés, fiche de poste chargée, statut MongoDB |
| **Rafraîchissement** | Auto-polling toutes les 5s via `GET /system/status` |
| **Bouton Launch** | Déclenche `POST /orchestrator/run-stream` et émet l'événement `pipeline:launch` |
| **Bouton Interrupt** | Appelle `POST /orchestrator/interrupt` et émet `pipeline:interrupt` |
| **Gestion d'erreurs** | Affichage des erreurs réseau/API en rouge |
| **Déverrouillage auto** | Le bouton se débloque automatiquement via les événements `pipeline:complete` et `pipeline:error` |
| **Pipeline global actif** | Polling `GET /system/status` toutes les 5 s : le bouton "Pipeline en cours..." reste actif tant que des candidats sont en `READY_FOR_INTERVIEW` / `INTERVIEW_COMPLETED` (entretiens non terminés) |

### 2. LangGraphVisualizer.jsx — Suivi du Graphe en Temps Réel

**Rôle :** Se connecte au flux SSE et affiche l'état des 4 nœuds du pipeline.

| Fonctionnalité | Détail |
|---|---|
| **Connexion SSE** | `POST /orchestrator/run-stream` avec `ReadableStream` |
| **4 nœuds visuels** | 🔍 Sourcing → 📊 Matching → 🎥 Salon Vidéo → 🧠 Évaluation RAG |
| **Code couleur** | Gris (attente), Bleu animé (en cours), Vert (validé), Rouge (rejeté/erreur) |
| **Terminal de logs** | Zone défilante avec timestamps, types colorés (info, succès, erreur, système) |
| **Indicateur Live** | Badge vert animé "SSE Connecté" / "Live" |
| **Reset automatique** | Réinitialise tous les nœuds à "En attente" après interruption ou fin du pipeline |
| **Son de fin 🔔** | Joue `frontend/src/assets/fin.mp3` **au moment exact** où le dernier agent s'arrête et où le rapport final est généré (détection de `all_evaluated=true` via `GET /system/status`) — une seule fois par run, réarmé à chaque lancement de pipeline |

**Code couleur des nœuds :**

```js
const STATUS_CONFIG = {
  waiting:   { icon: "far fa-circle",          color: "text-gray-300", bg: "bg-gray-50"   },
  running:   { icon: "fas fa-spinner fa-spin",  color: "text-blue-500", bg: "bg-blue-50"   },
  completed: { icon: "fas fa-check-circle",     color: "text-emerald-500", bg: "bg-emerald-50" },
  rejected:  { icon: "fas fa-times-circle",     color: "text-red-500", bg: "bg-red-50"    },
  error:     { icon: "fas fa-exclamation-circle",color: "text-red-500", bg: "bg-red-50"    },
};
```

### 3. CandidatesTable.jsx — Shortlist & Actions

**Rôle :** Affiche la liste des candidats traités avec actions.

| Colonne | Détail |
|---|---|
| **Nom** | Nom du candidat (depuis MongoDB) |
| **Email** | Email extrait du CV |
| **Score** | Badge vert (≥60%) ou rouge (<60%) avec indicateur de tendance |
| **Statut** | Badge pastel : Source, Matché, Prêt entretien, **Entretien terminé**, Rejeté, Évalué |
| **Recommandation IA** | Calculée depuis la moyenne des 6 scores : À recruter (≥7), À revoir (≥4), Rejeté |
| **Actions** | Bouton "📄 Rapport" (`/reports/download/{id}`), Bouton "🎥 Visio" (ouvre `/room?token=...&candidat_id=...`) |

**Filtres disponibles :** Tous, Source, Matché, Prêt entretien, Rejeté, Évalué

**Mise à jour temps réel :** Double mécanisme —
1. **Polling** `GET /candidats` toutes les 5 s : charge la shortlist depuis MongoDB au montage du composant (après un refresh de page) et réconcilie les statuts (`READY_FOR_INTERVIEW` → `INTERVIEW_COMPLETED` → `EVALUATED`), les scores et les tokens.
2. **Écoute des événements** `candidate:update` émis par le pipeline SSE pour les mises à jour instantanées.

**Badge "Entretien terminé"** (`INTERVIEW_COMPLETED`) : s'affiche en violet dès que le candidat a raccroché et que son évaluation est en cours de traitement.

### 4. LiveKitRoomWindow.jsx — Salon d'Entretien (popup)

**Rôle :** Composant autonome unique pour l'entretien vocal, chargé dans une popup via la route `/room?token=...&candidat_id=...`.

| Fonctionnalité | Détail |
|---|---|
| **Validation token** | Valide le token via `GET /interview/validate/{token}` puis récupère l'URL LiveKit |
| **Audio distant** | Fix autoplay policy via élément `<audio>` caché + `track.attach()` pour les tracks audio entrants |
| **Contrôles** | Micro (mute/unmute), Caméra (on/off), Raccrocher |
| **Avatar** | Professeur Penpen animé (SVG) avec indication "En train de parler..." |
| **Timer** | Chronomètre d'appel en direct |
| **États** | connecting, connected, error |
| **Erreurs** | Écran d'erreur si token ou ID candidat manquant |

### Commandes Frontend

```bash
# Installation
cd frontend && npm install

# Développement (port 5173)
npm run dev

# Build production
npm run build

# Prévisualisation du build
npm run preview

# Linting
npm run lint
```

### Communication inter-composants

Les composants communiquent via des **Custom Events** sur `window` :

| Événement | Émetteur | Destinataire | Payload |
|---|---|---|---|
| `pipeline:launch` | SystemStatus | LangGraphVisualizer | `{}` |
| `pipeline:interrupt` | SystemStatus | LangGraphVisualizer | `{}` |
| `pipeline:complete` | LangGraphVisualizer | SystemStatus | `{}` |
| `pipeline:error` | LangGraphVisualizer | SystemStatus | `{ detail: ... }` |
| `candidate:update` | LangGraphVisualizer | CandidatesTable | `{ _id, email, nom, matching_score, ... }` |

---

## Chargement automatique du fichier `.env`

Les modules `app/config/database.py` et `app/config/vector_db.py` chargent automatiquement le fichier `.env` à la racine du projet via `python-dotenv` :

```python
_env_path = Path(__file__).resolve().parent.parent.parent / ".env"
if _env_path.exists():
    load_dotenv(dotenv_path=_env_path)
```

Cela permet d'exécuter l'API sans Docker (`uvicorn app.api.main:app --port 8081`) en utilisant les variables d'environnement cloud (MongoDB Atlas, ChromaDB cloud, etc.).

---

## Persistance mémoire Redis — Conversation & État de session

### Architecture

La mémoire d'entretien est stockée dans **Redis Cloud** avec les mécanismes suivants :

| Couche | Fichier | Rôle |
|---|---|---|
| **Client Redis** | `app/infrastructure/redis/client.py` | Client async (keepalive, retry, timeout, pool 20 connexions) |
| **Memory Repository** | `app/application/agent/memory.py` | `load()` / `save()` — sérialisation JSON + TTL 24h |
| **Persistance temps réel** | `entrypoints/worker.py` | Handler `conversation_item_added` → sauvegarde à chaque message |
| **Sauvegarde finale** | `entrypoints/worker.py` | Handler `room.disconnected` → flush + nettoyage lock |
| **Anti-double-agent** | `entrypoints/worker.py` | Lock Redis `SETNX agent_lock:{room_name}` (non bloquant) |

### Format des clés Redis

```
interview_memory:v1:{room_name}
  → {
      "current_question_index": 5,
      "messages": [
        {"role": "agent", "content": "Bonjour..."},
        {"role": "interlocuteur", "content": "Je suis..."}
      ]
    }
```

**TTL** : 24h (86 400 s) — renouvelé à chaque `save()`.  
Les clés expirent automatiquement après l'entretien, aucun nettoyage manuel nécessaire.

### Cycle de vie complet

```
ENTRYPOINT (candidat rejoint la room)
  │
  ├── 1. Redis Lock (SETNX) → anti-double-agent (non bloquant si déjà présent)
  │
  └── _initialize_agent()
       │
       ├── 2. InterviewMemory.load(room_name) → restaure l'historique
       │      (retourne structure vide si première visite)
       │
       ├── 3. refresh_context() → injecte l'historique dans le prompt LLM
       │
       ├── 4. session.on("conversation_item_added") → handler de persistance
       │      (enregistré AVANT le premier message, donc aucun message perdu)
       │
       ├── 5. session.generate_reply() → premier message (accueil vocal)
       │
       └── (pendant l'entretien) → chaque message est persisté dans Redis
            via le handler on_conversation_item_added

SHUTDOWN (via ctx.add_shutdown_callback — mécanisme officiel LiveKit)
  │
  ├── InterviewMemory.save() → dernière sauvegarde (flush buffer)
  ├── Déclenchement garde anti-double → évaluation RAG Few-Shot
  ├── Fermeture du client Redis mémoire
  └── Redis lock DELETE → libère la room
```

### Normalisation des rôles

Les messages sont normalisés avant stockage pour garantir la cohérence :

| Rôle entrant | Rôle stocké |
|---|---|
| `user`, `interlocuteur`, `candidate` | `interlocuteur` |
| `assistant`, `agent` | `agent` |
| *autre* | tel quel |

### Gestion d'erreurs

- **Redis indisponible** : le système continue sans persistance (log warning, aucune exception bloquante)
- **Lock indisponible** : l'agent démarre quand même (log warning)
- **TTL automatique** : la clé expire après 24h d'inactivité, même en cas de shutdown non propre

---

## Résolution des problèmes audio (son)

Les logs d'erreur suivants ont été rencontrés et corrigés :

| Symptôme | Cause | Correction |
|---|---|---|
| "Agent deja actif dans cette room, abandon." Le son ne sort pas, l'agent ne démarre pas | Le lock Redis `SETNX` était bloquant. Si un crash précédent laissait le lock, l'agent se déconnectait immédiatement | Lock rendu non bloquant — l'agent continue même si le lock existe (TTL 1h finit par le libérer) |
| "En train de parler..." affiché mais aucun son audible | Le handler `TrackSubscribed` ne traitait que les tracks `video`, ignorant les tracks `audio` entrants | Ajout de `if (track.kind === "audio") track.attach()` dans les deux composants frontend |
| Son bloqué dans la popup (autoplay policy) | Le navigateur bloque `track.attach()` si la popup n'a pas eu d'interaction utilisateur | Ajout d'un élément `<audio ref={remoteAudioRef} autoPlay playsInline style={{ display:'none' }} />` explicite dans le DOM |

---

## Build Docker optimisé

Le `Dockerfile` a été optimisé pour :

- **Éviter les packages GPU inutiles** : PyTorch est installé depuis l'index CPU-only (`--extra-index-url https://download.pytorch.org/whl/cpu`), ce qui évite le téléchargement de ~366 MB de packages CUDA (`nvidia_cudnn`, etc.)
- **Installation par étapes** : Les packages sont groupés par dépendance pour une meilleure résilience réseau et un meilleur cache Docker
- **Poppler-utils inclus** : nécessaire pour `pdf2image` (conversion PDF → images pour Gemini OCR)
- **HF_TOKEN au build** : les modèles Silero VAD et sentence-transformers sont pré-téléchargés au build Docker. Passer `HF_TOKEN` comme build arg évite les rate-limits HuggingFace : `docker compose build` (le token est lu depuis `.env` via `args` dans `docker-compose.yml`)

---

## Structure du projet

```
.
├── app/
│   ├── agents/
│   │   ├── matching_agent.py       # Embedding + matching sémantique + enrichissement MongoDB
│   │   └── sourcing_agent.py       # Extraction PDF (Gemini OCR + PyMuPDF + fallback) + parsing NLP
│   ├── api/
│   │   ├── __init__.py
│   │   └── main.py                 # Endpoints orchestrateur LangGraph (SSE, interrupt, reports, interview/validate, interview/end)
│   ├── application/
│   │   ├── agent/
│   │   │   ├── memory.py           # Mémoire Redis (InterviewMemoryData)
│   │   │   └── recruteur_agent.py  # Agent LiveKit (prompt système)
│   │   ├── evaluation/
│   │   │   └── runner.py           # Évaluation slow-path → MongoDB via Motor
│   │   └── sourcing_matching/
│   │       ├── pipeline.py         # Orchestrateur sourcing + matching
│   │       └── types.py            # MatchedCandidateResult
│   ├── config/
│   │   ├── __init__.py
│   │   ├── auto_scan.py            # Scan automatique data/cvs/ et data/job_description/
│   │   ├── context.py              # Contexte dynamique candidat (MongoDB + ChromaDB → LLM)
│   │   ├── database.py             # Client Motor + get_db() + create_indexes() + .env auto-loading
│   │   └── vector_db.py            # Client ChromaDB (cloud HTTP ou local persistent) + .env auto-loading
│   ├── core/entities/              # Entités domaine (dataclasses)
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── nlp_evaluator.py        # CustomMLEvaluator + fallback heuristique
│   ├── infrastructure/
│   │   ├── database/
│   │   │   ├── session.py
│   │   │   └── models/
│   │   │       └── context.py
│   │   ├── providers/
│   │   │   ├── context.py          # InterviewContext + load_interview_context (RAG PDF)
│   │   │   ├── gemini_llm.py       # LLM Gemini pour l'évaluation RAG Few-Shot
│   │   │   └── turn_handling.py    # Configuration du tour de parole
│   │   └── redis/
│   │       └── client.py
│   ├── models/
│   │   ├── schemas.py              # Pydantic v2 : CandidatSchema, EvaluationSchema (6 scores)
│   │   └── saved_models/
│   ├── orchestration/
│   │   ├── __init__.py
│   │   ├── state.py               # RecruitmentState (TypedDict)
│   │   └── graph.py               # StateGraph 6 nœuds + routeur conditionnel
│   └── utils/
│       ├── __init__.py
│       └── pdf_generator.py       # Génération du rapport PDF (ReportLab)
├── frontend/
│   ├── index.html
│   ├── eslint.config.js
│   ├── vite.config.js
│   ├── package.json
│   └── src/
│       ├── App.jsx
│       ├── main.jsx
│       ├── index.css
│       └── components/
├── data/
│   ├── cvs/                        # Dossier scanné automatiquement (CVs PDF/TXT)
│   │   └── cv.pdf
│   ├── job_description/            # Dossier scanné automatiquement (fiches de poste)
│   │   └── job_description.txt
│   └── chroma_db/                  # Persistance ChromaDB (mode local)
├── entrypoints/
│   ├── api.py                      # FastAPI (port 8000)
│   ├── token_server.py             # Jetons LiveKit + static (port 8001)
│   └── worker.py                   # Agent LiveKit (vocal)
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
├── .env                            # Variables d'environnement (MongoDB, Redis, ChromaDB, LiveKit, API keys)
└── README.md
```

---

## Flux de données complet

### Entretien vocal (Worker LiveKit)

```
Candidat rejoint la room (recrut-{préfixe}-interview)
  → resolve_candidat_doc() : retrouve le vrai document MongoDB
    (ObjectId tronqué du room_name → uuid → email)
  → Charge la fiche de poste depuis MongoDB (la plus récente,
    sinon fallback data/job_description.txt)
  → build_candidate_context() : MongoDB (nom, compétences) + ChromaDB (score cosinus)
  → RecruteurAgent (prompt fusionné 4 couches : persona +
    CV + Fiche de poste + contexte dynamique candidat + historique Redis)
  → Accueil vocal personnalisé : "Bonjour {Nom}, je suis le
    Professeur Penpen, votre recruteur..." — l'agent salue le
    candidat avant de poser ses questions
  → Candidat (voix) → Deepgram STT → LLM (OpenAI GPT-5.3) → Cartesia TTS → Candidat (audio)
                           ↓                                    ↓
                      Redis (mémoire)                    Évaluation RAG Few-Shot
                                              (6 scores + forces/faiblesses)
                                               ↓
                                        MongoDB.candidats
                                     ($push evaluation complète)
                                     (decision_status → EVALUATED)
```

### Pipeline Orchestré (LangGraph)

```
POST /orchestrator/run-stream (SSE)
  → scan automatique de data/cvs/
  → Pour chaque CV :
      node_sourcing : PDF → MongoDB (tous les champs) → ChromaDB
      node_matching : cosinus CV ↔ JD
      Route : shortlisté (≥0.60) → node_prepare_interview → READY_FOR_INTERVIEW
              rejeté (<0.60)    → node_reject_candidate → REJECTED_LOW_SCORE
  → Flux SSE temps réel vers le frontend React
```

### Interface utilisateur (Frontend React)

```
Navigateur → http://localhost:5173/
  ↓
SystemStatus  → GET  /system/status           (polling 5s)
              → POST /orchestrator/run-stream  (bouton Launch)
              → POST /orchestrator/interrupt   (bouton Interrupt)
              ← événement pipeline:complete    (déverrouillage auto)
              ← événement pipeline:error       (déverrouillage auto)
  ↓
LangGraphVisualizer → POST /orchestrator/run-stream (SSE ReadableStream)
                    → émet pipeline:complete / pipeline:error / candidate:update
  ↓
CandidatesTable → GET /candidats/{id}/pdf-report (bouton Rapport → PDF application/pdf)
                → window.open(/room?token=...) (bouton Visio)
                ← événement candidate:update    (mise à jour temps réel)
  ↓
LiveKitRoomWindow → /room?token=...&candidat_id=... (popup)
                  → GET /interview/validate/{token}
                  → Connexion LiveKit
                  → track.attach(audio) → son diffusé
```

---

## Configuration

### Variables d'environnement (`.env`)
```env
# LiveKit
LIVEKIT_URL=wss://smartrecruit-ai-hc9kdutg.livekit.cloud
LIVEKIT_API_KEY=...
LIVEKIT_API_SECRET=...

# MongoDB (Atlas ou local)
MONGODB_URI=mongodb+srv://user:pass@cluster0.xxxxx.mongodb.net/?appName=Cluster0

# Redis (Cloud)
REDIS_URL=redis://default:pass@host:port

# --- ChromaDB Configuration ---
# Mode Cloud (prioritaire si CHROMA_HOST est défini)
CHROMA_HOST=api.trychroma.com
CHROMA_API_KEY=ck-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
CHROMA_TENANT=xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
CHROMA_DATABASE=SmartRecrutAI-db

# Mode Local (utilisé si CHROMA_HOST n'est pas défini)
# CHROMA_PERSIST_DIR=./data/chroma_db

# Taille des lots d'insertion ChromaDB (défaut 250 — la limite serveur
# Cloud est ~300 documents par requête add()/upsert())
# CHROMA_BATCH_SIZE=250

# Gemini — clé gratuite : https://aistudio.google.com/app/apikey
GOOGLE_API_KEY=AIzaSy...

# Évaluation RAG Few-Shot — modèle, température et retries Gemini
# (utilisés par app/infrastructure/providers/gemini_llm.py)
# GEMINI_EVAL_MODEL=gemini-3.5-flash
# GEMINI_EVAL_TEMPERATURE=0.2
# GEMINI_EVAL_MAX_RETRIES=3

# Hugging Face Token (évite le rate-limit au build Docker)
# https://huggingface.co/settings/tokens
HF_TOKEN=hf_...

# Orchestrator API — utilisée par le worker LiveKit pour déclencher
# l'évaluation en arrière-plan (POST /orchestrator/evaluate-background).
# Par défaut http://localhost:8081 ; dans Docker : http://orchestrator-api:8081
ORCHESTRATOR_URL=http://localhost:8081

# Évaluation LLM parallélisée — nombre d'appels Gemini simultanés
# pendant l'évaluation d'un entretien (défaut 3)
EVAL_CONCURRENCY=3

# RAG Few-Shot — nombre de cas étalonnés et seuil de similarité
# RAG_TOP_K=3
# RAG_SIMILARITY_THRESHOLD=0.80

# --- LiveKit Cloud Inference ---
# Tous les composants (STT, LLM, TTS) passent par livekit.agents.inference
# qui route automatiquement vers Deepgram, OpenAI et Cartesia via LiveKit Cloud.
# Aucune clé API directe n'est requise dans .env pour ces composants.
```

---

## Commandes

```bash
# Installation des dépendances Python
pip install -r requirements.txt

# Lancement de l'orchestrator API (port 8081)
# .env est chargé automatiquement
python -m uvicorn app.api.main:app --host 0.0.0.0 --port 8081

# Lancement de l'API consultation (port 8000)
uvicorn entrypoints.api:app --port 8000

# Frontend React (développement)
cd frontend && npm install && npm run dev

# Linting frontend
cd frontend && npm run lint

# Build Frontend (production)
cd frontend && npm run build

# Docker Compose (tous les services)
docker compose up -d --build
```

---

## Contrainte absolue

Le code est **100% asynchrone** (`async`/`await`) du worker LiveKit jusqu'aux appels MongoDB/Redis/ChromaDB/LangGraph. Aucun appel bloquant.

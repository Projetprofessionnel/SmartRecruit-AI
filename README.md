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

### OCR via Google Gemini Vision API pour PDFs scannés

L'extraction de texte des PDFs suit une stratégie à plusieurs niveaux :

1. **Gemini Vision API** (`google-genai` via `gemini-3.6-flash`) — **moteur OCR prioritaire** : conversion page → image (via `pdf2image` à 200 DPI) → reconnaissance IA. Gratuit, très précis, support français/anglais.
2. **PyMuPDF** — fallback : extraction du texte sélectionnable pour les PDFs textuels.
3. **pdfminer.six** — dernier fallback pour PDFs textuels complexes.

#### Gestion des quotas et rate-limiting

Le modèle `gemini-3.6-flash` (free tier) est limité à **20 requêtes/jour**. La fonction `_extract_with_gemini` intègre un **retry automatique avec backoff exponentiel** (5s, 10s, 20s) sur les erreurs 429 (`RESOURCE_EXHAUSTED`) pour chaque page du PDF.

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
| `app/orchestration/graph.py` | Nœud `node_evaluation` du graphe |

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
- **Garde anti-double évaluation** : `POST /interview/end` et le worker (`_shutdown_agent`) partagent une même garde basée sur `decision_status == "EVALUATED"` ou `evaluation_status in ("in_progress", "done")`. Le déclencheur écrit `evaluation_status: "in_progress"` avant de lancer la tâche asynchrone ; `evaluate_interview()` le passe à `"done"` une fois le rapport persisté. Ainsi, quel que soit celui des deux chemins qui se déclenche en premier, l'évaluation n'est jamais lancée deux fois.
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

SHUTDOWN (room.disconnected)
  │
  ├── InterviewMemory.save() → dernière sauvegarde (flush buffer)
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
│   │   │   ├── llm.py
│   │   │   ├── stt.py
│   │   │   ├── tts.py
│   │   │   └── turn_handling.py
│   │   └── redis/
│   │       └── client.py
│   ├── models/
│   │   ├── schemas.py              # Pydantic v2 : CandidatSchema, EvaluationSchema (6 scores)
│   │   └── saved_models/
│   ├── orchestration/
│   │   ├── __init__.py
│   │   ├── state.py               # RecruitmentState (TypedDict)
│   │   └── graph.py               # StateGraph 6 nœuds + routeur conditionnel
│   └── static/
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
  → Candidat (voix) → Deepgram STT → LLM → ElevenLabs TTS → Candidat (audio)
                           ↓                        ↓
                      Redis (mémoire)        Évaluation RAG Few-Shot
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
CandidatesTable → GET /reports/download/{id}  (bouton Rapport)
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

# Gemini OCR — clé gratuite : https://aistudio.google.com/app/apikey
GOOGLE_API_KEY=AIzaSy...

# STT / LLM / TTS keys
DEEPGRAM_API_KEY=...
ELEVEN_API_KEY=...
GROQ_API_KEY=...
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

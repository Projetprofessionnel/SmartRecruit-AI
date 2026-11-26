# SmartRecrut AI — Architecture multi-agents (LiveKit + LangGraph + MongoDB + Redis + ChromaDB)

[![Licence Apache 2.0](https://img.shields.io/badge/Licence-Apache%202.0-FF6B00?style=for-the-badge&logo=apache&logoColor=white)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-FFD43B?style=for-the-badge&logo=python&logoColor=3776AB)](https://www.python.org/)
[![Orchestration LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-8B5CF6?style=for-the-badge&logo=langchain&logoColor=white)](https://langchain-ai.github.io/langgraph/)
[![Docker Compose](https://img.shields.io/badge/Docker-Compose-00B8D9?style=for-the-badge&logo=docker&logoColor=white)](docker-compose.yml)

## Résumé

Agent de recrutement IA **100% asynchrone** avec pipeline vocal LiveKit (STT → LLM → TTS), **injection contextuelle dynamique** (MongoDB + ChromaDB → LLM), évaluation automatique des entretiens par **RAG Few-Shot** (base de benchmarks ChromaDB + LLM Gemini), **Pipeline de Sourcing & Matching Sémantique** (OCR Gemini + embeddings ChromaDB), et **Orchestration multi-agents LangGraph** (sourcing → matching → entretien LiveKit → évaluation RAG Few-Shot).

Le pipeline **reste actif tant que tous les candidats shortlistés n'ont pas terminé leur entretien avec l'agent recruteur et n'ont pas été évalués** : dès qu'un candidat raccroche, son statut passe de `READY_FOR_INTERVIEW` à `INTERVIEW_COMPLETED`, puis à `EVALUATED` lorsque le rapport est généré et téléchargeable via le bouton « Rapport » de la shortlist.

## Contribution et sécurité

Les contrôles locaux sont définis dans [`.pre-commit-config.yaml`](.pre-commit-config.yaml). Ils utilisent Gitleaks pour examiner les fichiers indexés avant chaque commit. Après l'installation des dépendances de développement, activez-les avec :

```bash
pre-commit install
pre-commit run --all-files
```

La suite Python se lance avec `pytest`; le frontend React propose `npm run lint` depuis `frontend/`. Le workflow GitHub Actions exécute Gitleaks, les tests Python, le lint et le build du frontend à chaque pull request et push vers `main`.

Avant de contribuer, consultez [CONTRIBUTING.md](CONTRIBUTING.md). Pour signaler une vulnérabilité — y compris une instruction malveillante cachée dans un CV ou une fiche de poste — suivez le canal privé décrit dans [SECURITY.md](SECURITY.md), sans créer d'issue publique.

---

## Vue d'ensemble du système

```
┌─────────────────────────────────────────────────────────────────────┐
│                        ENTRÉE UTILISATEUR                           │
│  (CVs PDF + fiche de poste déposés dans data/ ou uploadés via API) │
└────────────────────────────┬────────────────────────────────────────┘
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│  1. AGENT DE SOURCING                                               │
│     • Extraction PDF (Gemini Structured Output > PyMuPDF >          │
│       pdfminer.six)                                                 │
│     • Structuration NLP (nom, email, compétences, diplômes…)        │
│     • Persistance MongoDB + Vectorisation ChromaDB                  │
└────────────────────────────┬────────────────────────────────────────┘
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│  2. AGENT DE MATCHING                                               │
│     • Score hybride : cosinus brut + précision compétences          │
│       (all-MiniLM-L6-v2 + ChromaDB)                                 │
│     • Shortlist : score ≥ seuil (défaut 0.60)                       │
└────────────────────────────┬────────────────────────────────────────┘
                    ┌────────┴────────┐
                    ▼                  ▼
           Shortlisté ?         Rejeté (score < seuil)
                    │                  │
                    ▼                  ▼
┌───────────────────────────┐  ┌─────────────────────────────┐
│ 3. PRÉPARATION ENTRETIEN  │  │ REJET PERSISTÉ DANS MongoDB │
│    • Création salle LiveKit│  │ (REJECTED_LOW_SCORE)        │
│    • Jeton JWT + dispatch  │  └─────────────────────────────┘
│    • READY_FOR_INTERVIEW   │
└───────────┬───────────────┘
            ▼
┌─────────────────────────────────────────────────────────────────────┐
│  4. AGENT VOCAL LIVEKIT — « Professeur Penpen »                     │
│     • AgentSession : STT + LLM + TTS + VAD                          │
│     • Contexte RAG (CV + JD) + contexte dynamique candidat          │
│     • Mémoire conversationnelle Redis                               │
└────────────────────────────┬────────────────────────────────────────┘
                             ▼ (fin de l'entretien)
┌─────────────────────────────────────────────────────────────────────┐
│  5. AGENT D'ÉVALUATION RAG FEW-SHOT                                 │
│     • Extraction des paires Q/R de la transcription                 │
│     • Recherche RAG ChromaDB (top-K cas étalonnés ≥ seuil)          │
│     • LLM Gemini évalue par comparaison Few-Shot (6 critères)       │
│     • Agrégation + synthèse globale + recommandation                │
│     • Persistance MongoDB (rapport RH complet)                      │
└────────────────────────────┬────────────────────────────────────────┘
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│  6. DASHBOARD RECRUTEUR (API REST + Frontend React)                 │
│     • Consultation candidats, évaluations, rapports JSON/PDF        │
│     • Décision RH, suivi du pipeline en temps réel (SSE)            │
└─────────────────────────────────────────────────────────────────────┘
```

### Services (micro-services Docker interconnectés)

| Service | Port | Fichier | Rôle |
|---|---|---|---|
| **Orchestrator API** | 8081 | `app/api/main.py` | Pipeline LangGraph, SSE streaming, interruption, rapports JSON/PDF, candidats, interview validate/end, statut système |
| **API Consultation** | 8000 | `entrypoints/api/__init__.py` | Consultation MongoDB (candidats, évaluations, décisions RH) + endpoints sourcing/matching |
| **Token Server** | 8001 | `entrypoints/token_server.py` | Jetons LiveKit (`GET /token`) + interface web statique (`app/static/`) |
| **Worker LiveKit** | — | `entrypoints/worker/` | Agent vocal « Professeur Penpen » (CLI : `python -m entrypoints.worker start`) |
| **MongoDB** | 27017 | image `mongo:6.0` | Stockage persistant (candidats, évaluations, shortlists, fiches de poste) |
| **Redis** | 6379 | image `redis:7-alpine` | Mémoire texte d'entretien + état de session + locks anti-double-agent |
| **ChromaDB** | — | cloud HTTP ou local | Base vectorielle (embeddings CV ↔ JD + benchmarks d'évaluation) |
| **Frontend React** | 5173 | `frontend/` | Dashboard RH (Vite + Tailwind CSS) |

> ⚠️ Ne pas lancer `entrypoints.api` et `app.api.main` sur le même port (conflit de binding). Chacun a son rôle propre.

### Diagramme des dépendances

```
entrypoints/worker/ (LiveKit Agent vocal)
  ├── app/application/agent/recruteur_agent.py   (persona + prompt)
  │     ├── app/config/context.py                (contexte dynamique MongoDB+ChromaDB)
  │     └── app/application/agent/memory.py      (mémoire Redis)
  ├── entrypoints/worker/shutdown.py
  │     └── POST {ORCHESTRATOR_URL}/orchestrator/evaluate-background
  │           └── app/application/evaluation/runner.py
  │                 └── app/agents/evaluation_agent.py
  │                       ├── app/services/eval_rag_service.py
  │                       │     ├── app/config/vector_db.py (ChromaDB)
  │                       │     └── data/benchmarks/eval_benchmarks.json
  │                       └── app/infrastructure/providers/gemini_llm.py
  │
app/api/main.py (Orchestrator API 8081)
  ├── app/api/routers/{system,orchestrator,reports,candidates,interviews}.py
  ├── app/orchestration/graph.py (LangGraph)
  │     ├── app/orchestration/nodes/*.py
  │     ├── app/agents/sourcing_agent.py  (paquet app/agents/sourcing/)
  │     └── app/agents/matching_agent.py  (paquet app/agents/matching/)
  └── app/config/{database,vector_db,auto_scan}.py

entrypoints/api/ (API consultation 8000)
  └── entrypoints/api/routers/{candidates,reports,sourcing}.py
```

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

Tous les champs extraits par **Gemini** (`profil`, `experience_years`, `diplomes`, `certifications`, `langues`, `centres_interet`, `localisation`, `experiences`) sont **intégralement persistés** dans MongoDB — aucune donnée extraite n'est perdue.

---

## Les 4 Agents

| # | Agent | Rôle | Fichiers sources | Type |
|---|-------|------|------------------|------|
| 1 | **Sourcing Agent** | Extrait et structure les CVs PDF | `app/agents/sourcing_agent.py` + paquet `app/agents/sourcing/` | Backend (Gemini Structured Output) |
| 2 | **Matching Agent** | Calcule l'adéquation CV ↔ Fiche de Poste | `app/agents/matching_agent.py` + paquet `app/agents/matching/` | Backend (sentence-transformers + ChromaDB) |
| 3 | **Recruteur Agent (Professeur Penpen)** | Mène l'entretien vocal en temps réel | `entrypoints/worker/`, `app/application/agent/recruteur_agent.py`, `app/config/context.py`, `app/application/agent/memory.py` | Vocal LiveKit |
| 4 | **Évaluateur RAG Few-Shot** | Note la transcription sur 6 axes | `app/agents/evaluation_agent.py` + paquet `app/agents/evaluation/`, `app/services/eval_rag_service.py` | LLM + RAG |

> **Note d'architecture** : les anciens modules monolithiques ont été refactorisés en packages par responsabilité (`app/agents/sourcing/`, `app/agents/matching/`, `app/agents/evaluation/`, `app/services/rag/`, `app/orchestration/nodes/`, `entrypoints/worker/`, `app/api/routers/`, `app/utils/pdf/`). Les modules canoniques (`sourcing_agent.py`, `matching_agent.py`, `evaluation_agent.py`, `graph.py`, `eval_rag_service.py`) réexportent les symboles publics pour une compatibilité totale des imports.

---

## Agent 1 — Sourcing Agent

**Fichiers** : `app/agents/sourcing_agent.py`, paquet `app/agents/sourcing/` (`processor.py`, `pdf_ocr.py`, `gemini_client.py`, `text_extraction.py`, `prompts.py`, `types.py`)

### Rôle fonctionnel
Traduire un CV PDF brut en **données structurées propres** (nom, email, compétences, diplômes, expériences, langues…) et les indexer dans **MongoDB** (persistance) et **ChromaDB** (recherche vectorielle).

### Extraction PDF — stratégie en cascade

| Ordre | Moteur | Usage |
|---|---|---|
| 1 | **Gemini Structured Output** (`google-genai`, `gemini-3.5-flash`) | **Chemin unique** pour `process_pdf_cv()` — conversion de chaque page en image PNG via `pdf2image` (200 DPI), puis génération JSON structuré via `response_schema` Pydantic |
| 2 | **PyMuPDF** (`fitz`) | Texte brut pour le **RAG statique** (`extract_text_from_pdf`) |
| 3 | **pdfminer.six** | Dernier fallback de `extract_text_from_pdf` |

> **Précision clé** : `process_pdf_cv()` n'utilise **que** Gemini Structured Output. Les parseurs regex hérités ne servent que de fallback texte-à-texte (`extract_structured_cv_from_text`, avec fallback heuristique `_fallback_extract_from_text`). Si Gemini échoue après toutes les tentatives, une `ValueError` est levée **volontairement** pour éviter de polluer MongoDB avec des données non structurées.

### Schéma Pydantic de sortie (`CVDataSchema`)
Passé à Gemini via `response_schema` pour garantir un JSON conforme :

```
CVDataSchema :
  nom: str
  email: Optional[str]
  telephone: Optional[str]
  localisation: Optional[str]
  profil: Optional[str]
  experience_years: int       # années cumulées (calcul strict : somme des postes)
  competences: list[str]
  diplomes: list[str]
  certifications: list[str]
  langues: list[LangueItem]   # {langue, niveau}
  centres_interet: list[str]
  experiences: list[ExperienceItem]  # {poste, entreprise, duree, description}
```

La sortie est convertie en dataclass legacy `StructuredCV` par `_gemini_data_to_structured()` (expériences → textes multi-lignes, langues → dicts `{langue, niveau}`).

### Gestion des quotas / rate-limiting
- Retry avec **backoff exponentiel** sur les erreurs `429` / `RESOURCE_EXHAUSTED` : attente `2^tentative × 5s`, `max_retries=3` par appel.
- Appels via l'**API Chat one-shot** du SDK `google-genai` (`client.chats.create(...).send_message(...)`) conformément à la recommandation officielle du SDK (évite le warning AFC de `Models.generate_content`).
- Si la réponse structurée arrive en texte JSON simple (pas `response.parsed`), un **fallback de parsing** tente `json.loads` + validation Pydantic.

### Données écrites par l'agent

| Cible | Contenu |
|---|---|
| **MongoDB** (`candidats`) | `uuid`, `nom`, `email`, `telephone`, `cv_url`, `cv_filename`, `competences`, `profil`, `experience_years`, `diplomes`, `certifications`, `langues`, `centres_interet`, `localisation`, `experiences`, `created_at`, `evaluations: []` |
| **ChromaDB** (`cv_embeddings`) | `id = uuid`, embedding du `matching_text` (voir Agent 2), metadata `{nom, email, cv_url, competences, document_type}` |

### Outils & configs
- **API key** : `GOOGLE_API_KEY` dans `.env`
- **Modèle vision/texte** : `gemini-3.5-flash`
- **Conversion PDF→image** : `poppler-utils` (binaire `pdftoppm`) + `pdf2image`
- **Normalisation texte** : espaces multiples → un seul, `\n{3,}` → `\n\n`

---

## Agent 2 — Matching Agent

**Fichiers** : `app/agents/matching_agent.py`, paquet `app/agents/matching/` (`matcher.py`, `embeddings.py`, `profile.py`, `skills.py`), `app/config/vector_db.py`

### Rôle fonctionnel
Mesurer l'adéquation entre le CV d'un candidat et la fiche de poste, produire un **score hybride [0.0 – 1.0]** et décider de la shortlist (**seuil par défaut ≥ 0.60**).

### Modèle d'embedding (singleton lazy)
```python
SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")  # 384 dimensions
```
Chargé une seule fois en mémoire (cache global), préchargeable via `preload_embeddings_model()` au démarrage du worker.

### Construction du profil textuel (`build_matching_profile`)
Le texte d'embedding n'est **pas** le CV brut : c'est un **profil métier concentré** :

```
Profil: <résumé>
Compétences clés: Python, SQL, Docker, ...
Diplômes: Master … | Licence …
Certifications: … | …
Expériences professionnelles:
- Data Analyst (Entreprise): description
```

La fiche de poste subit la même transformation (`build_jd_profile_from_text` ou `build_job_matching_profile` si JD JSON structuré) pour aligner les formats et maximiser la similarité cosinus.

### Formule du score hybride (100 % dynamique, configurable)

Le score final d'adéquation d'un candidat combine deux sous-scores :

```
S_final = W_vector × S_vec + W_skills × S_skills
```

| Symbole | Définition | Valeur / Variable d'env |
|---|---|---|
| `S_vec` | Similarité **cosinus brute** entre l'embedding du profil CV et celui du profil JD — **aucun recalibrage min-max** | `cos(θ) ∈ [0, 1]` |
| `S_skills` | **Précision de couverture** des compétences requises : `\|Compétences requises ∩ Compétences candidat\| / \|Compétences requises\|` | `[0, 1]` |
| `W_vector` | Poids de la composante vectorielle | `MATCHING_WEIGHT_VECTOR` (défaut `0.7`) |
| `W_skills` | Poids de la composante compétences | `MATCHING_WEIGHT_SKILLS` (défaut `0.3`) |
| Seuil shortlist | Score minimal pour entrer en shortlist | `MATCHING_SHORTLIST_THRESHOLD` (défaut `0.60`) |

Les deux poids sont **normalisés par leur somme** (leur valeur absolue importe peu : 70/30 ≡ 0.7/0.3). Aucun cache : chaque exécution du pipeline recalcule les scores et réécrit `matching_score` dans MongoDB et `score_cosinus` dans la collection `shortlists`.

**Calcul du cosinus brut** (`S_vec`) — embeddings produits par `all-MiniLM-L6-v2` (384 dimensions) sur les profils textuels concentrés :

```
                  CV⃗ · JD⃗
S_vec = cos(θ) = ───────────
                 ‖CV⃗‖ × ‖JD⃗‖
```

**Calcul de la précision des compétences** (`S_skills`) — comparaison normalisée (minuscules, suppression des parenthèses) :

```
                |Compétences requises ∩ Compétences candidat|
S_skills = ───────────────────────────────────────────────────
                        |Compétences requises|
```

> Choix de la **précision** plutôt que l'indice de Jaccard (`|intersection| / |union|`) : le Jaccard pénalisait doublement les CVs riches en compétences hors périmètre (dénominateur `|union|` gonflé) et retombait très souvent à 0.0. Combiné à l'ancien recalibrage min-max (qui saturait tout cosinus ≥ 0.65 à 1.0 alors que le cosinus typique CV↔JD se situe dans `[0.40, 0.65]`), il produisait un score constant de 0.60 pour tous les candidats. Le correctif : cosinus brut + précision + poids 0.7/0.3.

#### Exemple numérique concret

Fiche de poste « Data Scientist » exigeant : `{Python, SQL, Machine Learning, NLP, Docker}` (5 compétences requises).

| Candidat | `S_vec` (cosinus brut) | Compétences candidat | `S_skills` | `S_final = 0.7·S_vec + 0.3·S_skills` |
|---|---|---|---|---|
| A — profil très proche | 0.62 | Python, SQL, ML, NLP, Docker (5/5) | 1.0 | `0.7×0.62 + 0.3×1.0 = 0.734` ✅ shortlisté |
| B — profil moyen | 0.55 | Python, SQL (2/5) | 0.4 | `0.7×0.55 + 0.3×0.4 = 0.505` ❌ rejeté |
| C — profil faible | 0.45 | Excel (0/5) | 0.0 | `0.7×0.45 + 0.3×0.0 = 0.315` ❌ rejeté |
| D — skills parfaits, cosinus moyen | 0.50 | 2/2 exigées (JD à 2 compétences) | 1.0 | `0.7×0.50 + 0.3×1.0 = 0.650` ✅ shortlisté |

**Interprétation managériale** : le cosinus mesure la **proximité sémantique globale** des profils ; la précision compétences mesure la **couverture des exigences formalisées**. Un candidat qui possède toutes les compétences requises compense un cosinus moyen (cas D) ; un candidat très proche sémantiquement mais sans les compétences explicites ne passe pas le seuil (cas C).

### Extraction des compétences requises de la JD
- `extract_skills_from_jd_text()` : détection des sections (« Compétences », « Skills », « Profil recherché », « Exigences »…) et extraction des items (splits sur virgule/puces).
- Fallback : scan de **+60 mots-clés techniques** connus (`python`, `sql`, `docker`, `aws`, `power bi`, `communication`, …) dans le texte JD.
- Si la JD est un JSON structuré : lecture directe de `competences_requises` / `competences`.

### Requête ChromaDB (`match_job_description`)
1. Prépare le profil JD (structuré ou texte reformaté)
2. Encode la JD avec le modèle
3. `collection.query(n_results=top_k, include=["metadatas","documents","distances","embeddings"])`
4. Pour chaque résultat :
   - Recalcule le **cosinus direct** entre l'embedding CV stocké et l'embedding de la requête (plus fiable que `distances`)
   - Si cosinus = 0 → re-encode le document stocké, puis fallback sur `1 / (1 + distance)`
   - Enrichit depuis MongoDB (`_enrich_from_mongodb()`) : résout l'`_id` MongoDB du candidat (par `uuid` puis `email`), met à jour nom/email/cv_url

### Sortie : `MatchedCV`

```python
@dataclass(frozen=True)
class MatchedCV:
    candidat_id: Optional[str]   # ObjectId Mongo ou uuid Chroma
    nom: Optional[str]
    email: Optional[str]
    cv_url: Optional[str]
    score_cosinus: float          # score hybride final [0.0 – 1.0]
    score_vectoriel: float = 0.0  # cosinus brut (sous-score, jamais aplati)
    score_skills: float = 0.0     # précision de couverture des compétences
```

Résultats triés par score décroissant. Un calcul direct sans ChromaDB existe aussi : `compute_matching_score_direct()`.

### Données écrites
- **MongoDB** : `matching_score`, `is_shortlisted` persistés sur le document candidat (par le graphe ET par la Phase 2 du batch SSE)
- **ChromaDB** : `upsert_cv_embedding()` stocke le `matching_text` dans `cv_embeddings` avec metadata complète (la clé `competences` n'est incluse que si la liste est non vide — ChromaDB rejette les listes vides)

---

## Agent 3 — Recruteur Agent « Professeur Penpen » (LiveKit Vocal)

**Fichiers** : `entrypoints/worker/` (`agent.py`, `config.py`, `context.py`, `persistence.py`, `shutdown.py`, `__main__.py`), `app/application/agent/recruteur_agent.py`, `app/application/agent/memory.py`, `app/config/context.py`, `app/infrastructure/providers/context.py`, `app/infrastructure/providers/turn_handling.py`

### Rôle fonctionnel
Mener un **entretien vocal en temps réel** avec le candidat : accueil personnalisé, questions adaptatives basées sur le CV et la fiche de poste, sauvegarde continue de la conversation, et déclenchement de l'évaluation à la fin.

> **Note technique** : `entrypoint` et `prewarm` vivent dans `entrypoints/worker/agent.py` (module importable) et non dans `__main__.py` — LiveKit Agents sérialise (pickle) ces fonctions pour les sous-processus `multiprocessing` lancés via forkserver/spawn.

### Pipeline temps réel (LiveKit Cloud Inference)

Toutes les briques vocales passent par `livekit.agents.inference`, qui route automatiquement vers les fournisseurs via **LiveKit Cloud** (facturation LiveKit). **Aucune clé API directe Deepgram/OpenAI/Cartesia n'est requise dans `.env`.**

| Brique | Technologie | Configuration |
|---|---|---|
| **STT** (voix → texte) | Deepgram `nova-3`, langue `fr` | `inference.STT(model="deepgram/nova-3:fr")` — compatible français africain/européen |
| **LLM** (génération réponse) | OpenAI `gpt-5.3-chat-latest` | `inference.LLM(model="openai/gpt-5.3-chat-latest")` |
| **TTS** (texte → voix) | Cartesia `sonic-3`, voix française dédiée | `inference.TTS(model="cartesia/sonic-3", voice="9626c31c-bec5-4cca-baa8-f8ba9e84c8bc", language="fr")` |
| **VAD** (détection de parole) | Silero | Chargé en `prewarm()` |
| **Transport** | LiveKit Cloud (WebRTC) | `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET` |
| **Tour de parole** | TurnHandlingOptions personnalisé | `endpointing.min_delay=1.8s`, `max_delay=3.2s`, `interruption.enabled=True`, `min_interruption_duration=0.8s` |

### Séquence d'initialisation (`initialize_agent`)

```
1. Memoire Redis        InterviewMemory.load(room_name) → restaure l'historique
2. Résolution candidat  resolve_candidat_doc(préfixe du room_name)
3. Fiche de poste       MongoDB job_descriptions (la plus récente) sinon fallback data/job_description/
4. Texte CV             cv_text stocké en base, sinon fallback data/
5. Contexte dynamique   build_candidate_context() (MongoDB + ChromaDB)
6. Injection unique     agent.refresh_context(chat_ctx, interview_memory, candidate_ctx)
                        (update_instructions async — propage réellement le prompt au LLM)
7. Handler persistance  session.on("conversation_item_added", ...) — AVANT le premier message
8. Accueil vocal        session.say("Bonjour {Nom}, je suis le Professeur Penpen…")
                        (session.say synthétise DIRECTEMENT via TTS, sans passer par le LLM)
```

### Personnalité & Prompt système (`recruteur_agent.py`)

Le prompt est construit en **4 couches fusionnées** par `make_system_prompt()` :

```
1. BASE_RECRUTEUR_SYSTEM_PROMPT
   └─ Identité "Professeur Penpen", ton vouvoiement courtois camerounais,
      structure (accueil → technique → mise en situation → conclusion),
      contrainte "réponses courtes, une seule question à la fois"

2. CONTEXTE DYNAMIQUE CANDIDAT (prioritaire)
   └─ build_candidate_context() : nom, email, niveau d'adéquation qualitatif
      (Excellent/Très bon/Bon/Moyen/Faible selon le score cosinus),
      compétences détectées (top 5), extrait CV (800 car.), points clés à vérifier

3. RAG STATIQUE (toujours injecté)
   └─ === CONTENU CV CANDIDAT === (texte brut)
      === FICHE DE POSTE (JOB DESCRIPTION) === (texte brut)

4. HISTORIQUE D'ENTRETIEN (Redis)
   └─ Messages précédents formatés "ROLE: contenu" + current_question_index
```

### Contexte dynamique candidat (`app/config/context.py`)

`build_candidate_context(candidat_id, job_description)` exécute :

1. **MongoDB** : résolution du document par `_id` (ObjectId) → `uuid` → `email` ; récupère nom, compétences, uuid
2. **ChromaDB** : encode la JD, requête top 5 de `cv_embeddings`, recalcule le cosinus **brut** avec l'embedding du candidat cible ; construit des extraits pertinents (snippets 200 car. des top 3)
3. **Génération du prompt enrichi** :

```
=== PROFIL CANDIDAT ===
Nom : …
Email : …
Niveau d'adéquation avec la fiche de poste : Bon (score: 0.67)
Compétences détectées : Python, SQL, Docker
Points clés à vérifier pendant l'entretien :
  • Valider ses compétences en Python
  • Valider ses compétences en SQL
Extrait du CV :
…
```

**Performance** : préchargement global au `prewarm()` du worker (`preload_embeddings_model()`, `preload_chroma()`, `preload_mongodb()`) → objectif < 300 ms. L'indexation des benchmarks RAG est lancée dans un **thread daemon** au prewarm pour ne pas bloquer la voix.

### Anti-double-agent (lock Redis)

Lock `SETNX agent_lock:{room_name}` **non bloquant** (TTL 1 h) : si un crash précédent a laissé le lock, l'agent démarre quand même (log warning). Le lock est supprimé au shutdown.

### Résolution du candidat (`resolve_candidat_doc`)

L'identifiant transporté dans le nom de salle (`recrut-{12 premiers hex de l'ObjectId}-interview`) est résolu vers le vrai document MongoDB par :
1. **ObjectId complet** (`ObjectId.is_valid`)
2. **Préfixe ObjectId** (12 hex) — via requête `$expr + $regexMatch` sur `$_id` converti en string
3. **uuid** ChromaDB
4. **email**

Cette résolution est utilisée par le worker, par `POST /interview/end`, par l'évaluateur et par la route PDF.

### Fin d'entretien — séquence garantie

```
Candidat clique "Raccrocher" (LiveKitRoomWindow.jsx)
        │
        ▼
POST /interview/end  (app/api/routers/interviews.py)
  ├─ resolve_candidat_doc(candidat_id)
  ├─ transcription = body.transcription (généralement vide)
  │    └─ si vide : recharge depuis Redis
  │        _load_transcript_from_redis(room_name)
  │        → GET interview_memory:v1:{room_name} → format "ROLE: contenu"
  ├─ $set decision_status = "INTERVIEW_COMPLETED"  (posé AVANT le déclenchement,
  │    pour que le frontend affiche immédiatement "Entretien terminé")
  └─ _trigger_evaluation_if_needed(...)
       └─ garde : decision_status == "EVALUATED" ou evaluation_status == "done"
           → sinon asyncio.create_task(evaluate_interaction_async(...))

(parallèlement) Worker shutdown (ctx.add_shutdown_callback) → shutdown_agent()
  ├─ InterviewMemory.save() → flush mémoire
  ├─ même garde anti-double → skip si déjà traité
  └─ sinon : notify_evaluate_background(candidat_id, transcription)
       └─ HTTP POST fire-and-forget (thread daemon urllib, timeout 10s)
            → POST /orchestrator/evaluate-background
            → garde côté API + asyncio.create_task(...)
  ├─ fermeture client mémoire Redis
  └─ DELETE agent_lock:{room_name}
```

> **Correctif rapidité — découplage du cycle de vie LiveKit** : le worker n'exécute plus l'évaluation lourde (RAG + embeddings + N appels LLM) dans son propre event loop (elle serait tuée au teardown du job). Il notifie l'API Orchestrator par HTTP ; l'évaluation tourne en tâche de fond dans le processus API et survit au shutdown de la room. URL configurable via `ORCHESTRATOR_URL` (défaut `http://localhost:8081` ; `http://orchestrator-api:8081` dans Docker).

### Outils & configs
- **Env** : `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`, `MONGODB_URI`, `REDIS_URL`, `GOOGLE_API_KEY`, `ORCHESTRATOR_URL`
- **Redis** : `app/infrastructure/redis/client.py` (client async, keepalive, timeout, pool 20 connexions, `decode_responses=True`)
- **Lancement** : `python -m entrypoints.worker start`

---

## Agent 4 — Évaluateur RAG Few-Shot

**Fichiers** : `app/agents/evaluation_agent.py` (module canonique), paquet `app/agents/evaluation/` (`service.py`, `prompts.py`, `types.py`, `candidat_resolution.py`, `llm_eval.py`), `app/services/eval_rag_service.py` + paquet `app/services/rag/` (`constants.py`, `benchmarks.py`, `qa_extraction.py`, `search.py`, `embeddings.py`, `types.py`), `app/application/evaluation/runner.py`, `data/benchmarks/eval_benchmarks.json`

### Rôle fonctionnel
Noter **objectivement** la transcription de l'entretien sur **6 critères**, en comparant chaque réponse du candidat à des **cas étalonnés** (Few-Shot prompting) stockés en base vectorielle, puis persister un rapport RH complet.

Le système **n'entraîne aucun modèle de Machine Learning** : l'idée centrale est le **Few-Shot prompting avec retrieval augmenté (RAG)** — au lieu de demander au LLM de noter « dans le vide », on lui fournit, pour chaque question, les **cas étalonnés les plus similaires** (question + réponse de référence + scores + justification) et on lui demande de noter **par comparaison**.

### Où le LLM intervient-il dans le RAG ?

| Brique | Technologie | LLM ? |
|---|---|---|
| **Retrieval** (recherche des cas) | `all-MiniLM-L6-v2` + ChromaDB | ❌ Non — modèle d'embeddings (384 dims) |
| **Génération** (évaluation) | Gemini `gemini-3.5-flash` (SDK `google-genai`) | ✅ Oui |

> ⚠️ **Le retrieval n'utilise aucun LLM.** La similarité est calculée dans l'espace vectoriel (cosinus) entre l'embedding de la question et ceux des cas étalonnés. Le LLM n'intervient **qu'à la génération**. L'évaluateur utilise **exclusivement Gemini** (`GOOGLE_API_KEY`) — chemin LLM distinct de l'agent vocal (LiveKit Inference).

### Flux complet

```
Transcription LiveKit (texte brut)
        │
        ▼
1. INDEXATION (idempotente, versionnée)
   eval_benchmarks.json → ChromaDB (collection eval_benchmarks)
        │
        ▼
2. EXTRACTION Q/R
   "AGENT: … / CANDIDAT: …" → [{question, reponse}, …]
        │   boucle sur chaque paire (EN PARALLÈLE, sémaphore EVAL_CONCURRENCY)
        ▼
3. RETRIEVAL (le "R" du RAG — PAS de LLM ici)
   embedding question+réponse (all-MiniLM-L6-v2, normalisés)
   → top-K cas étalonnés dans ChromaDB
   → filtre par seuil de similarité (0.80 par défaut)
        │
        ▼
4. GÉNÉRATION (LLM Gemini gemini-3.5-flash)
   SYSTEM_PROMPT (barème 6 critères)
   + [QUESTION] + [RÉPONSE] + [bloc Few-Shot : cas étalonnés]
   → JSON {6 scores, commentaire, forces, faiblesses}
        │
        ▼
5. AGRÉGATION
   moyennes des 6 critères sur toutes les questions évaluées
        │
        ▼
6. SYNTHÈSE GLOBALE (2ᵉ appel LLM)
   synthèse + forces/faiblesses globales + recommandation
   (normalisée : "A recruter" | "Revoir" | "Rejeter")
        │
        ▼
7. PERSISTANCE MongoDB
   $push dans candidats.evaluations + $set scores/statuts
   (decision_status=EVALUATED, evaluation_status=done)
```

### Étape 1 — Indexation des cas étalonnés (`index_benchmarks_in_chromadb`)

- Source : `data/benchmarks/eval_benchmarks.json` — scénarios Q/R validés manuellement par un expert RH.
- Collection ChromaDB : **`eval_benchmarks`**.
- **Hash SHA-256** du contenu JSON (`benchmark_source_hash` dans les métadonnées de collection) : si le fichier change (ou collection héritée non versionnée) → **purge totale** puis ré-indexation ; si identique → **skip** (idempotence).
- Texte vectorisé par cas : **`question + "\n" + réponse_de_référence`** (concaténation), vecteurs **normalisés** (norme 1).
- Métadonnées stockées : `question`, `reference_answer`, les 6 scores, `justification`.
- **Pourquoi question + réponse ?** L'index est construit sur ce format **et la requête aussi** (question + réponse du candidat) : cela lève l'asymétrie index/requête et améliore nettement la pertinence du retrieval.
- Insertion par lots de `CHROMA_BATCH_SIZE` (défaut 250 — limite serveur ChromaDB Cloud ~300 par requête `add()`/`upsert()`).
- `ensure_benchmarks_indexed()` est appelé au démarrage (prewarm worker + lifespan API) et au début de `evaluate_interview()` (garde : si l'indexation échoue, l'évaluation continue **sans** contexte Few-Shot — le système ne bloque jamais, avec une nouvelle tentative forcée).

### Étape 2 — Extraction des paires Question/Réponse (`extract_qa_pairs`)

Patterns de locuteurs reconnus (insensibles à la casse) :

| Locuteur | Patterns |
|---|---|
| **Agent** | `AGENT:`, `Professeur Penpen:`, `Recruteur:`, `Assistant:`, `[AGENT]` |
| **Candidat** | `CANDIDAT:`, `Interlocuteur:`, `Candidat:`, `Vous:`, `User:`, `[CANDIDAT]`, `USER:` |

Règles de regroupement :
1. Les lignes consécutives d'un **même locuteur** (séparées par une ligne vide) sont **fusionnées** en un seul tour de parole.
2. Chaque tour `agent` est apparié avec le **premier tour `candidat` suivant** → paire `{question, reponse}`.
3. **Fallback 1** — aucun marqueur détecté : alternance ligne à ligne (`agent`, `candidat`, …) selon l'index pair/impair.
4. **Fallback 2** — aucune paire construite : tout le texte de l'agent et celui du candidat agrégés en une seule paire géante.

### Étape 3 — Retrieval : recherche sémantique (`build_rag_context_for_question`)

1. **Texte de requête** : `question + "\n" + réponse_candidat` (même format que l'index).
2. **Embedding** avec `all-MiniLM-L6-v2`, `normalize_embeddings=True`.
3. `collection.query(query_embeddings=[...], n_results=min(TOP_K, count), include=["metadatas", "documents", "distances"])`.
4. **Conversion distance → similarité** : pour des vecteurs unitaires, `||u − v||² = 2 − 2·cos(u, v)` donc **`cos(u, v) = 1 − d²/2`** (formule exacte).
5. **Filtrage par seuil** (`RAG_SIMILARITY_THRESHOLD`, défaut **0.80**) : seuls les cas avec `similarity >= seuil` sont injectés. Si aucun cas ne passe → contexte vide → le LLM évalue sur ses connaissances générales (**graceful degradation**, jamais d'erreur). Seuil ≤ 0 → désactivation du filtre.
6. **Tri** par similarité décroissante.

Paramètres configurables (env) :

| Variable | Défaut | Rôle |
|---|---|---|
| `RAG_TOP_K` | `3` | Nombre de cas similaires retournés par question |
| `RAG_SIMILARITY_THRESHOLD` | `0.80` | Seuil minimum de similarité cosinus |

Robustesse : recherche encapsulée dans `try/except` (échec ChromaDB → `[]`, jamais de crash) ; métadonnées lues via helpers sécurisés ; fallback sur le document stocké si `reference_answer` manque.

### Étape 4 — Génération LLM : le prompt Few-Shot

**Prompt système (`SYSTEM_PROMPT`)** : identité d'évaluateur expert objectif ; méthode comparative par rapport aux cas étalonnés (ou connaissances générales si aucun cas) ; barème détaillé des 6 critères ; règles (« si la réponse est MEILLEURE que la référence, note au-dessus ; si INFÉRIEURE, note en dessous ») ; forces/faiblesses spécifiques et concrètes ; **sortie JSON strict** :

```json
{
  "score_pertinence": 8.5,
  "score_clarte": 7.0,
  "score_coherence": 8.0,
  "score_maitrise_technique": 9.0,
  "score_soft_skills": 7.5,
  "score_argumentation": 6.5,
  "commentaire": "...",
  "forces": ["..."],
  "faiblesses": ["..."]
}
```

**Prompt utilisateur** : `[QUESTION POSÉE]` + `[RÉPONSE DU CANDIDAT]` + blocs `--- CAS ÉTALONNÉ : bench-XXX ---` (question référence, réponse référence, 6 scores, justification) + consigne de comparaison + « Retourne UNIQUEMENT le JSON ».

**Appel LLM (`evaluate_single_qa`)** :
1. `build_evaluation_llm()` → `GeminiLLM` (`gemini-3.5-flash`, SDK `google-genai` AsyncClient).
2. `await llm.generate(system_prompt=..., user_prompt=...)` — session **Chat one-shot** (`client.chats.create(...).send_message(...)`), sortie JSON forcée via `response_mime_type="application/json"`.
3. **Extraction JSON robuste** (`_extract_json_object`) : premier `{` → dernier `}`, puis `json.loads`.
4. **Bornage des scores** `max(0.0, min(10.0, x))`.
5. Champs absents ou non numériques → `None` → la question est marquée **non évaluée** et **exclue des moyennes** (pas de score à 0 injuste).

**Fournisseur LLM (`app/infrastructure/providers/gemini_llm.py`)** :
- `GeminiLLM.generate(*, system_prompt, user_prompt) -> str` — méthode unique, asynchrone.
- `build_evaluation_llm() -> GeminiLLM` — fabrique du LLM d'évaluation.
- **Retry automatique sur quota 429 (`RESOURCE_EXHAUSTED`)** : attend le délai `retryDelay` retourné par Google (formats « Please retry in 35s » ou `"retryDelay": "35s"`, borné à 65 s, défaut 8 s) puis relance, jusqu'à `GEMINI_EVAL_MAX_RETRIES` fois. Sans cela, toutes les questions d'un entretien seraient marquées non évaluées en cas de pic de charge sur le free tier.

| Variable d'environnement | Défaut | Description |
|---|---|---|
| `GEMINI_EVAL_MODEL` | `gemini-3.5-flash` | Modèle utilisé pour l'évaluation RAG Few-Shot |
| `GEMINI_EVAL_TEMPERATURE` | `0.2` | Température basse pour une notation cohérente et reproductible |
| `GEMINI_EVAL_MAX_RETRIES` | `3` | Nombre de tentatives par appel en cas d'erreur 429 |

### Les 6 critères (note sur 10)

| Critère | Clé MongoDB | Description |
|---|---|---|
| Pertinence | `score_pertinence` | Le candidat répond-il précisément à la question ? |
| Clarté | `score_clarte` | Réponse structurée, claire, compréhensible ? |
| Cohérence | `score_coherence` | Logique et cohérente avec le profil ? |
| Maîtrise Technique | `score_maitrise_technique` | Vocabulaire technique approprié ? |
| Soft Skills | `score_soft_skills` | Compétences relationnelles démontrées ? |
| Argumentation | `score_argumentation` | Exemples concrets et justifications ? |

### Étape 5 — Agrégation (`EvaluationReport.compute_averages`)

- Seules les questions avec **les 6 scores non-None** (`is_evaluated()`) comptent.
- Chaque critère est moyenné **sur le nombre de valeurs disponibles** (les `None` sont ignorés).
- `moyenne_generale` = moyenne arithmétique des 6 moyennes de critères.

### Étape 6 — Synthèse globale (2ᵉ appel LLM, `generate_synthese`)

- Construit un **résumé condensé** des évaluations (question, moyenne, forces/faiblesses, commentaire tronqué) + moyennes globales par critère.
- Demande un JSON : `synthese_globale` (3-5 phrases), `forces_globales`, `faiblesses_globales`, `recommandation`, `recommandation_justification`.
- **Recommandation normalisée** (`_normalize_recommandation`) vers l'une des 3 valeurs métier : `A recruter` / `Revoir` / `Rejeter` — avec fallback déterministe sur la moyenne générale si le LLM renvoie une valeur invalide.
- Échec LLM → valeurs par défaut + justification générée depuis les moyennes.

### Étape 7 — Persistance MongoDB

**Résolution du candidat** : `resolve_candidat_doc(participant_identity)` (ObjectId / préfixe 12 hex / uuid / email).

**Candidat trouvé** :
```javascript
candidats.update_one(
  {"_id": candidat_oid},
  {"$push": {"evaluations": evaluation_dict},
   "$set": {"decision_status": "EVALUATED",
            "evaluation_status": "done",
            "evaluation_scores": {6 scores arrondis à 2},
            "decision": recommandation}}
)
```

**Candidat introuvable** : upsert par email (**candidat créé à la volée**) — sauf si l'identité ressemble à un hex sans `@` (identifiant technique irrésolvable) : l'évaluation est **abandonnée** pour ne jamais créer de « candidat fantôme ».

**Rapport persisté (structure)** :

```json
{
  "id": "uuid-v4",
  "score_pertinence": 8.5, "...": "6 scores moyens arrondis",
  "commentaires_ia": "synthèse",
  "forces": [...],
  "faiblesses": [...],
  "synthese": "synthèse",
  "decision": "A recruter",
  "decision_date": null,
  "decision_commentaire": null,
  "transcription_complete": "<transcription brute>",
  "date_entretien": "ISO-8601 UTC",
  "evaluations_detail": [
    {
      "question": "...",
      "reponse": "...",
      "scores": {"score_pertinence": …, "…": "6 critères"},
      "commentaire": "...",
      "forces": [...],
      "faiblesses": [...]
    }
  ]
}
```

### Garde anti-double évaluation

Trois déclencheurs convergent vers `evaluate_interview()` :
1. `POST /interview/end` (raccrochage candidat) → `_trigger_evaluation_if_needed`
2. Worker `_shutdown_agent()` (room.disconnected) → `POST /orchestrator/evaluate-background` (HTTP fire-and-forget découplé)
3. `POST /orchestrator/evaluate-transcript` (appel direct)

Double protection :
- **Verrou asyncio PAR CANDIDAT** (`_eval_task_locks`) détenu pendant toute la durée de l'évaluation dans `evaluate_interview()` — garantit qu'une seule tâche évalue un même candidat, quel que soit l'ordre d'arrivée des déclencheurs.
- **Garde d'états terminaux** : `decision_status == "EVALUATED"` ou `evaluation_status == "done"` → skip. Aucun statut `in_progress` n'est posé avant la tâche (l'anti-double est porté par le verrou, pas par un état intermédiaire).

Au démarrage de l'API Orchestrator, une **purge des évaluations orphelines** remet à zéro les `evaluation_status: "in_progress"` bloqués par une tâche interrompue (sinon un candidat ne pourrait plus jamais être ré-évalué après redémarrage).

### Évaluation LLM parallélisée

Dans `evaluate_interview()`, les paires Q/R sont évaluées **en parallèle** avec un sémaphore `EVAL_CONCURRENCY` (défaut `3`, configurable en env) au lieu d'être séquentielles. L'ordre des résultats est préservé (`asyncio.gather`) et le temps total est réduit d'un facteur ~3.

### Point d'entrée unique (`app/application/evaluation/runner.py`)

- `evaluate_interaction_async(participant_identity, transcript)` → délègue à `evaluate_interview()` (backward-compatible)
- `evaluate_interaction_background(...)` → `BackgroundTasks.add_task()` ou `asyncio.create_task()`

### Comportements dégradés (résilience)

| Scénario | Comportement |
|---|---|
| `eval_benchmarks.json` absent/invalide | Évaluation sans Few-Shot (connaissances générales) |
| Indexation ChromaDB en échec | Idem, warning loggé, pas de crash (retry forcé une fois) |
| Aucun cas ≥ seuil 0.80 | Contexte Few-Shot vide → évaluation sans référence |
| Recherche ChromaDB en échec | Retour `[]`, évaluation sans référence |
| LLM en échec sur une question | Question non notée, **exclue des moyennes**, `evaluation_error` loggée |
| LLM en échec pour la synthèse | Valeurs par défaut + justification déterministe |
| Transcription vide / sans paires Q/R | `return None` (aucun rapport créé) |
| Candidat introuvable (email valide) | Upsert par email → candidat créé à la volée |
| Identité hex-like irrésolvable | Abandon — aucun candidat fantôme créé |
| Collection de benchmarks obsolète | Hash SHA-256 détecte le changement → purge + ré-index |

---

## Rapport PDF d'évaluation

Une fois l'évaluation terminée (`decision_status = EVALUATED`), le recruteur peut télécharger en un clic un **rapport PDF structuré** généré à la volée par le backend. Le module ne lit jamais le PDF en base : il reconstruit un document de synthèse à partir du JSON d'évaluation du candidat.

### Module de génération (`app/utils/pdf_generator.py` + `app/utils/pdf/`)

| Composant | Rôle |
|---|---|
| `generate_candidate_pdf_report(report_json: dict) -> bytes` | Construit le PDF en mémoire (`io.BytesIO`) et retourne les octets — aucune écriture disque |
| `_sanitize_text(value) -> str` | Assainit le texte pour l'encodage WinAnsi (voir ci-dessous) |
| `SimpleDocTemplate` + `Platypus` | Mise en page letter, marges 36 pt, flux de « flowables » (`Paragraph`, `Table`, `HRFlowable`, `KeepTogether`) |

**Structure du rapport généré (5 sections) :**

1. **En-tête** — « SmartRecrut AI — Rapport d'Évaluation », identité candidat, email, score matching CV (%), moyenne entretien (/10), décision finale colorée et date ;
2. **Synthèse & justification** — la synthèse RAG Few-Shot du candidat + la justification de la décision (`decision_justification`) ;
3. **Tableau des notes métriques** — les 6 critères disposés en 2 colonnes de 2 paires ;
4. **Forces / Faiblesses** — deux colonnes sur fonds vert (`#DCFCE7`) et rouge (`#FEE2E2`) ;
5. **Transcripteur question par question** — chaque échange `Question / Réponse / Analyse agent` groupé via `KeepTogether` pour ne jamais séparer une question de sa réponse entre deux pages.

**Charte graphique** (cohérente avec le dashboard) : bleu nuit `#1E3A8A` (titres/en-têtes), teal `#0D9488`, gris sombre `#1F2937` (texte), gris clair `#F3F4F6` (fonds), vert `#16A34A` / orange `#D97706` / rouge `#DC2626` selon la décision.

> **Cas particulier — encodage WinAnsi** : les polices standard de ReportLab (Helvetica) n'encodent que `cp1252`. Les réponses LLM contiennent fréquemment des émojis ou symboles hors de ce jeu (ex. `😀`, `🚀`, tirets longs) qui faisaient planter `doc.build()` avec une `UnicodeEncodeError`. `_sanitize_text()` parcourt chaque caractère et remplace les non-encodables par un équivalent lisible (`—` → `-`, `«` → `"`, `…` → `...`, sinon `?`).

### Route de téléchargement (`app/api/routers/reports.py`)

```
GET /candidats/{candidat_id}/pdf-report
→ 200 : application/pdf, Content-Disposition: attachment; filename="Rapport_Evaluation_{nom}.pdf"
→ 404 : candidat introuvable
→ 400 : aucune évaluation disponible (entretien non terminé)
→ 500 : échec de génération (exception loggée, jamais silencieuse)
```

**Implémentation :**
- **Résolution du candidat** : `resolve_candidat_doc()` (ObjectId, uuid, email, room LiveKit) — même mécanisme que l'évaluation ;
- **`_build_report_payload(doc)`** : helper factorisé qui extrait la dernière évaluation du tableau `evaluations`, reconstruit le détail question par question pour les **anciens rapports** (rétrocompatibilité via la transcription brute : `_build_evaluations_detail_from_transcript`), et masque les identifiants techniques des « candidats fantômes » (nom/email hexadécimaux remplacés par des valeurs neutres). Partagé par la route JSON `GET /reports/download/{candidat_id}` et la route PDF — **zéro duplication de logique métier** ;
- **Nom de fichier** : `Rapport_Evaluation_{nom}.pdf` (espaces remplacés par `_`) ;
- **Dépendance** : `reportlab>=4.0.0` déclarée dans `requirements.txt`.

**Branchement frontend** : le bouton « Rapport » de `CandidatesTable.jsx` ouvre `${API_BASE}/candidats/{id}/pdf-report` (navigateur → téléchargement direct du PDF).

---

## Orchestration multi-agents LangGraph

**Fichiers** : `app/orchestration/graph.py` (canonique), `app/orchestration/graph_builder.py`, `app/orchestration/state.py`, `app/orchestration/interview.py`, `app/orchestration/nodes/` (`sourcing_node.py`, `matching_node.py`, `interview_node.py`, `evaluation_node.py`)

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
| `matching_score` | `float` | Score hybride [0.0 – 1.0] |
| `is_shortlisted` | `bool` | `True` si score ≥ seuil |
| `room_name` | `Optional[str]` | Salle LiveKit générée |
| `livekit_token` | `Optional[str]` | Jeton JWT LiveKit |
| `interview_token` | `Optional[str]` | Jeton de session (alias) |
| `transcript` | `Optional[str]` | Transcription de l'entretien |
| `evaluation_scores` | `Optional[Dict[str, float]]` | 6 scores RAG Few-Shot |
| `decision_status` | `str` | `SOURCED`, `MATCHED`, `READY_FOR_INTERVIEW`, `REJECTED_LOW_SCORE`, `INTERVIEW_COMPLETED`, `EVALUATED` |
| `error` | `Optional[str]` | Message d'erreur |

### Fonctions principales

| Fonction | Type | Description |
|---|---|---|
| `node_sourcing(state)` | `async` | Parse le PDF, persist MongoDB (tous les champs StructuredCV) + ChromaDB |
| `node_matching(state)` | `async` | Calcule le score hybride CV ↔ JD |
| `should_interview(state)` | synchrone | Routeur : shortlisté → entretien, sinon → rejet |
| `node_prepare_interview(state)` | `async` | Génère salle LiveKit + jeton JWT → `READY_FOR_INTERVIEW` |
| `node_reject_candidate(state)` | `async` | Marque `REJECTED_LOW_SCORE` dans MongoDB |
| `node_evaluation(state)` | `async` | Inférence RAG Few-Shot, persist rapport |
| `build_recruitment_graph()` | synchrone | Compile et retourne le `CompiledStateGraph` |
| `get_recruitment_graph()` | synchrone | Singleton thread-safe du graphe compilé |

Helpers LiveKit (`app/orchestration/interview.py`) : génération du `room_name` (`recrut-{préfixe}-interview`) et du jeton JWT.

### Cycle de vie complet des statuts (pipeline actif jusqu'à l'évaluation finale)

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
| `READY_FOR_INTERVIEW` | Salle LiveKit prête, token généré (« Prêt pour entretien ») | Nœud `node_prepare_interview` (score ≥ seuil) |
| `INTERVIEW_COMPLETED` | Candidat a raccroché, évaluation déclenchée en arrière-plan | `POST /interview/end` |
| `EVALUATED` | Évaluation terminée, rapport généré (« Évalué ») | `evaluate_interview()` persiste le rapport + `decision_status` |
| `REJECTED_LOW_SCORE` | Candidat non retenu | Nœud `node_reject_candidate` (score < seuil) |

**Détails clés :**

- **Statut `EVALUATED`** : rend le rapport téléchargeable via le bouton « Rapport » de la shortlist.
- **Pipeline considéré actif** : `any_pipeline_running()` retourne `true` tant qu'il existe des candidats en `READY_FOR_INTERVIEW` ou `INTERVIEW_COMPLETED`. Le bouton « Pipeline en cours... » du frontend reste donc actif jusqu'à l'évaluation du dernier candidat shortlisté (polling `GET /system/status` toutes les 5 s).
- **Persistance des scores** : `matching_score` est écrit dans le document candidat par `node_matching` (pipeline mono-CV) et par la Phase 2 du batch SSE. Le `GET /candidats` effectue en plus un **backfill** depuis la collection `shortlists` (`score_cosinus`) pour les anciens candidats afin de ne jamais afficher 0.0 %.
- **Préchargement du modèle d'embeddings** : `prewarm()` charge `all-MiniLM-L6-v2` au démarrage du worker (thread daemon), avant l'indexation des benchmarks RAG.
- **Timeouts de shutdown LiveKit augmentés** : `drain_timeout=120`, `session_end_timeout=60`, `shutdown_process_timeout=90` dans `WorkerOptions`.
- **Transcription rechargée depuis Redis** : le frontend du candidat ne transporte pas la transcription (le STT tourne côté worker). `POST /interview/end` recharge donc automatiquement la conversation depuis Redis (`interview_memory:v1:{room_name}`) via le `livekit_room` stocké en base, avant de déclencher l'évaluation. Le champ `transcription` du body reste prioritaire s'il est rempli.

---

## Mémoire Redis — Conversation & État de session

### Architecture

La mémoire d'entretien est stockée dans **Redis** avec les mécanismes suivants :

| Couche | Fichier | Rôle |
|---|---|---|
| **Client Redis** | `app/infrastructure/redis/client.py` | Client async (keepalive, retry, timeout, pool 20 connexions) |
| **Memory Repository** | `app/application/agent/memory.py` | `load()` / `save()` — sérialisation JSON + TTL 24h |
| **Persistance temps réel** | `entrypoints/worker/persistence.py` | Handler `conversation_item_added` → sauvegarde à chaque message |
| **Sauvegarde finale** | `entrypoints/worker/shutdown.py` | Flush mémoire + nettoyage lock |
| **Anti-double-agent** | `entrypoints/worker/agent.py` | Lock Redis `SETNX agent_lock:{room_name}` (non bloquant) |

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

agent_lock:{room_name}   → lock anti-double-agent (TTL 1h)
```

**TTL** : 24h (86 400 s) — renouvelé à chaque `save()`. Les clés expirent automatiquement après l'entretien, aucun nettoyage manuel nécessaire.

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

## Résolution des problèmes audio (historique des correctifs)

| Symptôme | Cause | Correction |
|---|---|---|
| « Agent deja actif dans cette room, abandon. » Le son ne sort pas, l'agent ne démarre pas | Le lock Redis `SETNX` était bloquant. Si un crash précédent laissait le lock, l'agent se déconnectait immédiatement | Lock rendu non bloquant — l'agent continue même si le lock existe (TTL 1h finit par le libérer) |
| « En train de parler... » affiché mais aucun son audible | Le handler `TrackSubscribed` ne traitait que les tracks `video`, ignorant les tracks `audio` entrants | Ajout de `if (track.kind === "audio") track.attach()` dans le composant frontend |
| Son bloqué dans la popup (autoplay policy) | Le navigateur bloque `track.attach()` si la popup n'a pas eu d'interaction utilisateur | Ajout d'un élément `<audio ref={remoteAudioRef} autoPlay playsInline style={{ display:'none' }} />` explicite dans le DOM |

---

## Scan automatique des CVs (`app/config/auto_scan.py`)

Au démarrage du serveur, le système scanne automatiquement les dossiers `data/cvs/` et `data/job_description/` :

| Dossier | Extensions supportées |
|---|---|
| `data/cvs/` | `.pdf`, `.txt` |
| `data/job_description/` | `.txt`, `.pdf`, `.md` |

Les résultats sont mis en cache et accessibles via `GET /system/status`.
Un endpoint `POST /system/refresh-scan` permet de forcer un nouveau scan à la demande.

### Préparer un jeu de données local

Avant d'exécuter le pipeline de sourcing, déposez vos CV PDF ou TXT dans `data/cvs/` et une fiche de poste dans `data/job_description/`. Pour évaluer utilement le classement, utilisez au moins 10 CV locaux incluant des profils proches et éloignés du poste. Assurez-vous d'avoir l'autorisation de traiter ces documents et ne les ajoutez jamais à Git.

Le dépôt fournit trois CV fictifs et `00_example_data_scientist.md`, une fiche de poste fictive choisie en premier par le scan alphabétique. Elle permet de tester le matching : le profil Amina doit être fortement aligné, Lucas partiellement aligné et Samira moins directement alignée. Remplacez ou supprimez ces fichiers pour une utilisation réelle.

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
client = chromadb.PersistentClient(path="./chroma_db")
```

### Variables d'environnement ChromaDB

| Variable | Obligatoire | Description |
|---|---|---|
| `CHROMA_HOST` | Oui (cloud) | Hôte du serveur ChromaDB (ex: `api.trychroma.com`) |
| `CHROMA_API_KEY` | Oui (cloud) | Token d'authentification |
| `CHROMA_TENANT` | Oui (cloud) | Tenant ID ChromaDB |
| `CHROMA_DATABASE` | Oui (cloud) | Nom de la base de données |
| `CHROMA_PERSIST_DIR` | Non (local) | Répertoire de persistance (défaut: `./chroma_db`) |
| `CHROMA_BATCH_SIZE` | Non | Taille des lots d'insertion dans ChromaDB Cloud (défaut: `250` ; limite serveur ~300 par requête `add()`/`upsert()`) |

Collections utilisées : `cv_embeddings` (profils CV) et `eval_benchmarks` (cas étalonnés d'évaluation).

---

## Endpoints API

### Orchestrator API — port 8081 (`app/api/main.py` + `app/api/routers/`)

Routeurs spécialisés : `system.py`, `orchestrator.py`, `reports.py`, `candidates.py`, `interviews.py` (modèles dans `app/api/models.py`, état global dans `app/api/state.py`, checks connectivité dans `app/api/checks.py`).

**Supervision système**

| Méthode | Endpoint | Description |
|---|---|---|
| `GET` | `/system/status` | État du système (CVs détectés, JD, MongoDB, Redis, ChromaDB, LiveKit, workers, pipeline running, progression évaluations, `all_evaluated`) |
| `POST` | `/system/refresh-scan` | Force un nouveau scan des dossiers `data/` |

**Orchestrateur LangGraph**

| Méthode | Endpoint | Description |
|---|---|---|
| `POST` | `/orchestrator/run-pipeline` | Pipeline complet mono-CV (upload PDF + JD) |
| `POST` | `/orchestrator/run-stream` | **Flux SSE** : sourcing → matching → LiveKit pour tous les CVs scannés automatiquement (3 phases) |
| `POST` | `/orchestrator/interrupt` | **Arrêt d'urgence** du pipeline en cours |
| `POST` | `/orchestrator/evaluate-transcript` | Évalue une transcription d'entretien via RAG Few-Shot |
| `POST` | `/orchestrator/evaluate-background` | Déclenche l'évaluation RAG Few-Shot **en arrière-plan** dans le processus API — appelé par le shutdown du worker LiveKit (fire-and-forget) |

**Entretien vocal**

| Méthode | Endpoint | Description |
|---|---|---|
| `GET` | `/interview/validate/{token}` | Valide un token d'entretien, crée room + agent dispatch LiveKit si nécessaire, retourne les infos candidat |
| `POST` | `/interview/end` | Notifie la fin d'un entretien (statut `INTERVIEW_COMPLETED`), recharge la transcription Redis si vide, déclenche l'évaluation RAG Few-Shot |

**Candidats & rapports**

| Méthode | Endpoint | Description |
|---|---|---|
| `GET` | `/candidats` | Liste tous les candidats triés du plus récent au plus ancien (statut, score avec backfill shortlists, tokens, scores d'évaluation) — polling frontend 5 s |
| `GET` | `/reports/download/{candidat_id}` | Télécharge le rapport RH au format JSON |
| `GET` | `/candidats/{candidat_id}/pdf-report` | Génère **à la volée** le rapport PDF d'évaluation (application/pdf, téléchargeable) — utilisé par le bouton « Rapport » du dashboard |

**Cycle de vie de l'API (lifespan)** : connexion MongoDB avec retries (5 × 3 s) + création des index → scan automatique `data/` → indexation des benchmarks RAG → purge des évaluations orphelines `in_progress`.

**Checks `/system/status`** : MongoDB, Redis et ChromaDB vérifiés **en parallèle** (`asyncio.gather`, timeout max ≈ 4 s, jamais la somme) ; LiveKit vérifié par présence des variables d'env + comptage des workers enregistrés.

### API Consultation — port 8000 (`entrypoints/api/`)

Routeurs : `candidates.py`, `reports.py`, `sourcing.py` (modèles `models.py`, sérialiseurs `serializers.py`).

| Méthode | Endpoint | Description |
|---|---|---|
| `GET` | `/candidats` | Liste tous les candidats (limité à 100) |
| `GET` | `/candidats/{id}` | Détail d'un candidat par son ObjectId |
| `GET` | `/candidats/{id}/evaluations` | Toutes les évaluations d'un candidat (6 scores) |
| `GET` | `/reports/candidat/{candidat_id}` | Rapport RH complet : profil + évaluations + décision |
| `POST` | `/reports/{evaluation_id}/decision` | Enregistre la décision RH (Validé / Rejeté / En attente) |
| `POST` | `/sourcing/process-cv` | Upload PDF CV → parsing → MongoDB (tous les champs) + embedding ChromaDB |
| `POST` | `/sourcing/match` | Texte JD → shortlist triée par score hybride |

### Token Server — port 8001 (`entrypoints/token_server.py`)

| Méthode | Endpoint | Description |
|---|---|---|
| `GET` | `/token?participant_name=...&room_name=...&identity=...` | Génère un jeton JWT LiveKit (grants `room_join`, `can_publish`, `can_subscribe`) |
| `GET` | `/` | Interface web statique (`app/static/index.html` + `script.js`) |

### Exemple de flux SSE (`POST /orchestrator/run-stream`)

```
event: start
data: {"total_cvs":2,"cv_files":["cv.pdf","cv.txt"],"job_description":"job_description.txt"}

event: node_sourcing
data: {"status":"running","cv":"cv.pdf","index":1,"total":2}

event: node_sourcing
data: {"status":"completed","candidat_id":"abc123","nom":"Jean","email":"jean@email.com","cv":"cv.pdf"}

event: node_matching
data: {"status":"running","phase":"matching_global","total":2}

event: node_matching
data: {"candidat_id":"abc123","nom":"Jean","status":"shortlisted","matching_score":0.872,
       "score_vectoriel":0.62,"score_skills":1.0,"is_shortlisted":true}

event: node_prepare_interview
data: {"status":"running","candidat_id":"abc123","nom":"Jean"}

event: node_prepare_interview
data: {"status":"completed","candidat_id":"abc123","nom":"Jean","room_name":"recrut-abc123-interview",
       "livekit_token":"...","interview_token":"..."}

event: awaiting_interviews
data: {"status":"awaiting","total_shortlisted":2,"message":"Candidats shortlistés. En attente de leur entretien avec l'agent recruteur."}

event: complete
data: {"status":"completed","total_sourced":2,"total_shortlisted":2,"shortlisted_ids":["abc123"]}
```

> L'event `awaiting_interviews` est émis **avant** `complete` dès qu'au moins un candidat est shortlisté. Il signale au frontend que le pipeline batch est terminé mais que le **pipeline global reste actif** : les candidats doivent encore passer leur entretien et être évalués.

Le pipeline batch comporte 3 phases : **Phase 1 — Sourcing** (chaque CV → MongoDB + ChromaDB), **Phase 2 — Matching global** (une seule requête ChromaDB pour tous les CVs, persistance des scores), **Phase 3 — Shortlist + LiveKit** (préparation des retenus). Une enveloppe `event_generator` garantit la libération du marqueur « batch » sur tous les chemins de sortie (fin normale, interruption, erreur, déconnexion client → `GeneratorExit`).

### CORS

Configuré pour `http://localhost:5173` (frontend React) sur les deux APIs.

---

## Frontend React

### Stack technique

| Technologie | Version | Rôle |
|---|---|---|
| **React** | 19+ | Bibliothèque UI |
| **Vite** | 8+ | Bundler / dev server |
| **Tailwind CSS** | 4+ (plugin `@tailwindcss/vite`) | Framework CSS utilitaire |
| **react-router-dom** | 7+ | Routage (route `/room` pour la popup d'entretien) |
| **livekit-client** | 2.9+ | Connexion WebRTC aux salons d'entretien |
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
| **Métriques** | Nombre de CVs détectés, fiche de poste chargée, statut MongoDB/Redis/ChromaDB/LiveKit |
| **Rafraîchissement** | Auto-polling toutes les 5s via `GET /system/status` |
| **Bouton Launch** | Déclenche `POST /orchestrator/run-stream` et émet l'événement `pipeline:launch` |
| **Bouton Interrupt** | Appelle `POST /orchestrator/interrupt` et émet `pipeline:interrupt` |
| **Gestion d'erreurs** | Affichage des erreurs réseau/API en rouge |
| **Déverrouillage auto** | Le bouton se débloque automatiquement via les événements `pipeline:complete` et `pipeline:error` |
| **Pipeline global actif** | Polling `GET /system/status` toutes les 5 s : le bouton « Pipeline en cours... » reste actif tant que des candidats sont en `READY_FOR_INTERVIEW` / `INTERVIEW_COMPLETED` |

### 2. LangGraphVisualizer.jsx — Suivi du Graphe en Temps Réel

**Rôle :** Se connecte au flux SSE et affiche l'état des nœuds du pipeline.

| Fonctionnalité | Détail |
|---|---|
| **Connexion SSE** | `POST /orchestrator/run-stream` avec `ReadableStream` |
| **Nœuds visuels** | 🔍 Sourcing → 📊 Matching → 🎥 Salon Vidéo → 🧠 Évaluation RAG |
| **Code couleur** | Gris (attente), Bleu animé (en cours), Vert (validé), Rouge (rejeté/erreur) |
| **Terminal de logs** | Zone défilante avec timestamps, types colorés (info, succès, erreur, système) |
| **Indicateur Live** | Badge vert animé « SSE Connecté » / « Live » |
| **Reset automatique** | Réinitialise tous les nœuds à « En attente » après interruption ou fin du pipeline |
| **Son de fin 🔔** | Joue `frontend/src/assets/fin.mp3` au moment exact où le dernier agent s'arrête et où le rapport final est généré (détection de `all_evaluated=true` via `GET /system/status`) — une seule fois par run, réarmé à chaque lancement |

**Code couleur des nœuds :**

```js
const STATUS_CONFIG = {
  waiting:   { icon: "far fa-circle",               color: "text-gray-300",    bg: "bg-gray-50"    },
  running:   { icon: "fas fa-spinner fa-spin",      color: "text-blue-500",    bg: "bg-blue-50"    },
  completed: { icon: "fas fa-check-circle",         color: "text-emerald-500", bg: "bg-emerald-50" },
  rejected:  { icon: "fas fa-times-circle",         color: "text-red-500",     bg: "bg-red-50"     },
  error:     { icon: "fas fa-exclamation-circle",   color: "text-red-500",     bg: "bg-red-50"     },
};
```

### 3. CandidatesTable.jsx — Shortlist & Actions

**Rôle :** Affiche la liste des candidats traités avec actions.

| Colonne | Détail |
|---|---|
| **Nom** | Nom du candidat (depuis MongoDB) |
| **Email** | Email extrait du CV |
| **Score** | Badge vert (≥ seuil) ou rouge (< seuil) avec indicateur de tendance |
| **Statut** | Badge pastel : Source, Matché, Prêt entretien, **Entretien terminé**, Rejeté, Évalué |
| **Recommandation IA** | Calculée depuis la moyenne des 6 scores : À recruter (≥7), À revoir (≥4), Rejeté |
| **Actions** | Bouton « 📄 Rapport » (`/candidats/{id}/pdf-report` → PDF), Bouton « 🎥 Visio » (ouvre `/room?token=...&candidat_id=...`) |

**Filtres disponibles :** Tous, Source, Matché, Prêt entretien, Rejeté, Évalué

**Mise à jour temps réel :** Double mécanisme —
1. **Polling** `GET /candidats` toutes les 5 s : charge la shortlist depuis MongoDB au montage du composant (après un refresh de page) et réconcilie les statuts (`READY_FOR_INTERVIEW` → `INTERVIEW_COMPLETED` → `EVALUATED`), les scores et les tokens.
2. **Écoute des événements** `candidate:update` émis par le pipeline SSE pour les mises à jour instantanées.

**Badge « Entretien terminé »** (`INTERVIEW_COMPLETED`) : s'affiche en violet dès que le candidat a raccroché et que son évaluation est en cours de traitement.

### 4. LiveKitRoomWindow.jsx — Salon d'Entretien (popup)

**Rôle :** Composant autonome unique pour l'entretien vocal, chargé dans une popup via la route `/room?token=...&candidat_id=...`.

| Fonctionnalité | Détail |
|---|---|
| **Validation token** | Valide le token via `GET /interview/validate/{token}` puis récupère l'URL LiveKit |
| **Audio distant** | Fix autoplay policy via élément `<audio>` caché + `track.attach()` pour les tracks audio entrants |
| **Contrôles** | Micro (mute/unmute), Caméra (on/off), Raccrocher |
| **Avatar** | Professeur Penpen animé (SVG) avec indication « En train de parler... » |
| **Timer** | Chronomètre d'appel en direct |
| **États** | connecting, connected, error |
| **Erreurs** | Écran d'erreur si token ou ID candidat manquant |

### Communication inter-composants

Les composants communiquent via des **Custom Events** sur `window` :

| Événement | Émetteur | Destinataire | Payload |
|---|---|---|---|
| `pipeline:launch` | SystemStatus | LangGraphVisualizer | `{}` |
| `pipeline:interrupt` | SystemStatus | LangGraphVisualizer | `{}` |
| `pipeline:complete` | LangGraphVisualizer | SystemStatus | `{}` |
| `pipeline:error` | LangGraphVisualizer | SystemStatus | `{ detail: ... }` |
| `candidate:update` | LangGraphVisualizer | CandidatesTable | `{ _id, email, nom, matching_score, ... }` |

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

## Build Docker optimisé

Le `Dockerfile` (base `python:3.11-slim`) a été optimisé pour :

- **Dépendances système** : `ffmpeg` (traitement audio), `libsndfile1`, `build-essential`, `poppler-utils` (nécessaire à `pdf2image` pour la conversion PDF → images destinées à l'OCR Gemini)
- **Éviter les packages GPU inutiles** : PyTorch est installé depuis l'index CPU-only (`--extra-index-url https://download.pytorch.org/whl/cpu`), ce qui évite le téléchargement de centaines de MB de packages CUDA
- **Installation par étapes** : les packages sont groupés par dépendance (livekit + légers → torch CPU → sentence-transformers/chromadb/spacy/langgraph) pour une meilleure résilience réseau et un meilleur cache Docker
- **HF_TOKEN au build** : les modèles Silero VAD et `all-MiniLM-L6-v2` sont pré-téléchargés au build Docker. Passer `HF_TOKEN` comme build arg évite les rate-limits HuggingFace : `docker compose build` (le token est lu depuis `.env` via `args` dans `docker-compose.yml`)

### Services docker-compose

| Service | Commande | Ports |
|---|---|---|
| `app` (worker vocal) | `python -m entrypoints.worker start` | — (interne) |
| `token-server` | `uvicorn entrypoints.token_server:app --port 8001` | 8001 |
| `api` (consultation) | `uvicorn entrypoints.api:app --port 8000` | 8000 |
| `orchestrator-api` | `uvicorn app.api.main:app --port 8081` | 8081 |
| `mongodb` | image `mongo:6.0` + healthcheck `mongosh ping` | 27017 |
| `redis` | image `redis:7-alpine` + AOF + healthcheck | 6379 |

Réseau interne `internal` (bridge) isolant les bases de données ; volumes persistants `mongo_data` et `redis_data`. Dans Docker, `ORCHESTRATOR_URL=http://orchestrator-api:8081` est injecté dans le worker.

---

## Tests

Suite de tests **pytest** avec mode asyncio automatique (`pytest.ini` : `testpaths = tests`, `asyncio_mode = auto`, warnings de dépréciation tiers filtrés).

```bash
pytest                # lance toute la suite
pytest tests/test_rag_service.py -v   # un fichier spécifique
```

| Fichier | Couverture |
|---|---|
| `tests/test_evaluation_agent.py` | Agent d'évaluation RAG Few-Shot |
| `tests/test_nlp_evaluator.py` | Évaluateur NLP / heuristiques |
| `tests/test_pdf_generator.py` | Génération du rapport PDF |
| `tests/test_rag_service.py` | Service RAG (extraction Q/R, indexation, recherche) |
| `tests/test_sourcing_matching_agent.py` | Agents sourcing & matching |

---

## Structure du projet

```
.
├── app/
│   ├── agents/
│   │   ├── sourcing_agent.py           # Module canonique (réexports)
│   │   ├── sourcing/                   # Paquet sourcing
│   │   │   ├── processor.py            # process_pdf_cv (chemin unique Gemini)
│   │   │   ├── pdf_ocr.py              # OCR Gemini structured output (pages → images)
│   │   │   ├── gemini_client.py        # Extraction texte → StructuredCV + conversion legacy
│   │   │   ├── text_extraction.py      # Fallback heuristique regex
│   │   │   ├── pdf_extraction.py       # PyMuPDF / pdfminer.six
│   │   │   ├── prompts.py              # Prompts Gemini
│   │   │   └── types.py                # CVDataSchema, StructuredCV
│   │   ├── matching_agent.py           # Module canonique (réexports)
│   │   └── matching/                   # Paquet matching
│   │       ├── matcher.py              # Score hybride, match_job_description, upsert embedding
│   │       ├── embeddings.py           # Singleton SentenceTransformer
│   │       ├── profile.py              # Profils textuels concentrés (CV & JD)
│   │       └── skills.py               # Précision compétences + extraction JD
│   ├── api/
│   │   ├── main.py                     # FastAPI Orchestrator (8081) + lifespan
│   │   ├── models.py                   # Modèles Pydantic des requêtes/réponses
│   │   ├── state.py                    # État global pipeline (marqueurs batch, interrupt)
│   │   ├── checks.py                   # Checks MongoDB/Redis/ChromaDB/LiveKit parallèles
│   │   └── routers/
│   │       ├── system.py               # /system/status, /system/refresh-scan
│   │       ├── orchestrator.py         # run-stream SSE, run-pipeline, interrupt, evaluate-*
│   │       ├── reports.py              # /reports/download, /candidats/{id}/pdf-report
│   │       ├── candidates.py           # GET /candidats (backfill scores shortlists)
│   │       └── interviews.py           # /interview/validate, /interview/end
│   ├── application/
│   │   ├── agent/
│   │   │   ├── memory.py               # Mémoire Redis (InterviewMemoryData)
│   │   │   └── recruteur_agent.py      # Agent LiveKit (prompt 4 couches)
│   │   ├── evaluation/
│   │   │   └── runner.py               # Point d'entrée évaluation (backward-compatible)
│   │   └── sourcing_matching/
│   │       ├── pipeline.py             # Orchestrateur sourcing + matching
│   │       └── types.py                # MatchedCandidateResult
│   ├── config/
│   │   ├── auto_scan.py                # Scan automatique data/cvs/ et data/job_description/
│   │   ├── context.py                  # Contexte dynamique candidat (MongoDB + ChromaDB → LLM)
│   │   ├── database.py                 # Client Motor + get_db() + create_indexes() + .env auto-loading
│   │   ├── preload.py                  # Prechargements lourds (embeddings, chroma, mongo)
│   │   └── vector_db.py                # Client ChromaDB (cloud HTTP ou local persistent)
│   ├── core/entities/                  # Entités domaine (candidat, évaluation)
│   ├── evaluation/                     # Évaluateur NLP/heuristique (fallback historique)
│   │   ├── nlp_evaluator.py, model.py, model_loader.py
│   │   ├── heuristics.py, transcript.py, types.py
│   ├── infrastructure/
│   │   ├── database/session.py         # Session DB
│   │   ├── providers/
│   │   │   ├── context.py              # InterviewContext + load_interview_context (RAG statique)
│   │   │   ├── gemini_llm.py           # LLM Gemini pour l'évaluation RAG Few-Shot
│   │   │   └── turn_handling.py        # Configuration du tour de parole
│   │   └── redis/client.py             # Client Redis async
│   ├── models/
│   │   ├── schemas.py                  # Pydantic v2 : CandidatSchema, EvaluationSchema (6 scores)
│   │   └── saved_models/               # Modèles sauvegardés (.gitkeep)
│   ├── orchestration/
│   │   ├── graph.py                    # Module canonique (réexports)
│   │   ├── graph_builder.py            # Construction/compilation StateGraph + singleton
│   │   ├── state.py                    # RecruitmentState (TypedDict)
│   │   ├── interview.py                # Helpers LiveKit (room name, jeton JWT)
│   │   └── nodes/                      # Nœuds du graphe
│   │       ├── sourcing_node.py, matching_node.py
│   │       ├── interview_node.py, evaluation_node.py
│   ├── services/
│   │   ├── eval_rag_service.py         # Module canonique RAG (réexports)
│   │   └── rag/                        # Paquet service RAG
│   │       ├── constants.py            # TOP_K, seuil, batch size, clés canoniques
│   │       ├── benchmarks.py           # Chargement + indexation versionnée (hash SHA-256)
│   │       ├── qa_extraction.py        # extract_qa_pairs (patterns locuteurs + fallbacks)
│   │       ├── search.py               # build_rag_context_for_question (cosinus 1 − d²/2)
│   │       ├── embeddings.py           # Embeddings normalisés
│   │       └── types.py                # RagContext, BenchmarkCase
│   ├── static/                         # Interface web du token server (index.html, script.js)
│   └── utils/
│       ├── pdf_generator.py            # Génération du rapport PDF (ReportLab)
│       ├── pdf/                        # sections.py, styles.py (structure du rapport)
│       ├── text_utils.py, vector_utils.py
├── entrypoints/
│   ├── token_server.py                 # Jetons LiveKit + static (port 8001)
│   ├── api/                            # API consultation (port 8000)
│   │   ├── __init__.py                 # FastAPI app + lifespan
│   │   ├── models.py, serializers.py
│   │   └── routers/                    # candidates.py, reports.py, sourcing.py
│   └── worker/                         # Agent vocal LiveKit (package)
│       ├── __main__.py                 # CLI (python -m entrypoints.worker start)
│       ├── agent.py                    # prewarm + entrypoint (importables pour pickle)
│       ├── config.py                   # Fabriques STT/LLM/TTS lazy + fallbacks
│       ├── context.py                  # initialize_agent (mémoire → contexte → accueil)
│       ├── persistence.py              # Handler conversation_item_added
│       └── shutdown.py                 # notify_evaluate_background + teardown
├── frontend/
│   ├── index.html, vite.config.js, eslint.config.js, package.json
│   ├── public/                         # favicon.svg, icons.svg
│   └── src/
│       ├── App.jsx, main.jsx, index.css
│       ├── assets/                     # fin.mp3 (son de fin de pipeline)
│       └── components/
│           ├── SystemStatus.jsx
│           ├── LangGraphVisualizer.jsx
│           ├── CandidatesTable.jsx
│           └── LiveKitRoomWindow.jsx
├── data/
│   ├── cvs/                            # Dossier scanné automatiquement (CVs PDF/TXT)
│   ├── job_description/                # Dossier scanné automatiquement (fiches de poste)
│   └── benchmarks/eval_benchmarks.json # Cas étalonnés RAG Few-Shot
├── chroma_db/                          # Persistance ChromaDB (mode local)
├── tests/                              # Suite pytest (asyncio_mode=auto)
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
├── pytest.ini
├── .env                                # Variables d'environnement (non versionné)
└── README.md
```

---

## Flux de données complets

### Entretien vocal (Worker LiveKit)

```
Candidat rejoint la room (recrut-{préfixe}-interview)
  → resolve_candidat_doc() : retrouve le vrai document MongoDB
    (ObjectId tronqué du room_name → uuid → email)
  → Charge la fiche de poste depuis MongoDB (la plus récente,
    sinon fallback data/job_description/)
  → build_candidate_context() : MongoDB (nom, compétences) + ChromaDB (score cosinus)
  → RecruteurAgent (prompt fusionné 4 couches : persona +
    CV + Fiche de poste + contexte dynamique candidat + historique Redis)
  → Accueil vocal personnalisé : "Bonjour {Nom}, je suis le
    Professeur Penpen, votre recruteur..." — l'agent salue le
    candidat avant de poser ses questions (session.say → TTS direct)
  → Candidat (voix) → Deepgram STT → LLM (OpenAI gpt-5.3-chat-latest)
    → Cartesia TTS → Candidat (audio)   [via LiveKit Cloud Inference]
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
  → Phase 1 — Pour chaque CV :
      node_sourcing : PDF → MongoDB (tous les champs) → ChromaDB
  → Phase 2 — Matching global :
      match_job_description : cosinus brut + précision compétences
      persistance matching_score / is_shortlisted
  → Phase 3 — Shortlist :
      node_prepare_interview : salle LiveKit + jeton JWT → READY_FOR_INTERVIEW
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
# LiveKit Cloud (transport WebRTC + Cloud Inference STT/LLM/TTS)
LIVEKIT_URL=wss://smartrecruit-ai-hc9kdutg.livekit.cloud
LIVEKIT_API_KEY=...
LIVEKIT_API_SECRET=...

# MongoDB (Atlas ou local)
MONGODB_URI=mongodb+srv://user:pass@cluster0.xxxxx.mongodb.net/?appName=Cluster0

# Redis (Cloud ou Docker)
REDIS_URL=redis://default:pass@host:port

# --- ChromaDB Configuration ---
# Mode Cloud (prioritaire si CHROMA_HOST est défini)
CHROMA_HOST=api.trychroma.com
CHROMA_API_KEY=ck-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
CHROMA_TENANT=xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
CHROMA_DATABASE=SmartRecrutAI-db

# Mode Local (utilisé si CHROMA_HOST n'est pas défini)
# CHROMA_PERSIST_DIR=./chroma_db

# Taille des lots d'insertion ChromaDB (défaut 250 — la limite serveur
# Cloud est ~300 documents par requête add()/upsert())
# CHROMA_BATCH_SIZE=250

# Gemini — clé gratuite : https://aistudio.google.com/app/apikey
# Utilisée par l'OCR des CVs ET l'évaluateur RAG Few-Shot
GOOGLE_API_KEY=AIzaSy...

# Évaluateur RAG Few-Shot — modèle, température et retries Gemini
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

# Matching hybride — poids du score et seuil de shortlist
# (normalisés par leur somme ; défauts 0.7 / 0.3 / 0.60)
# MATCHING_WEIGHT_VECTOR=0.7
# MATCHING_WEIGHT_SKILLS=0.3
# MATCHING_SHORTLIST_THRESHOLD=0.60

# --- LiveKit Cloud Inference ---
# Tous les composants vocaux (STT, LLM, TTS) passent par livekit.agents.inference
# qui route automatiquement vers Deepgram, OpenAI et Cartesia via LiveKit Cloud.
# Aucune clé API directe (DEEPGRAM_API_KEY, OPENAI_API_KEY, CARTESIA_API_KEY...)
# n'est requise dans .env pour ces composants.
```

---

## Commandes

```bash
# Installation des dépendances Python
pip install -r requirements.txt

# Lancement de l'Orchestrator API (port 8081)
# .env est chargé automatiquement
python -m uvicorn app.api.main:app --host 0.0.0.0 --port 8081

# Lancement de l'API consultation (port 8000)
uvicorn entrypoints.api:app --port 8000

# Serveur de jetons LiveKit (port 8001)
uvicorn entrypoints.token_server:app --port 8001

# Worker vocal LiveKit (CLI)
python -m entrypoints.worker start

# Frontend React (développement)
cd frontend && npm install && npm run dev

# Linting frontend
cd frontend && npm run lint

# Build Frontend (production)
cd frontend && npm run build

# Tests
pytest

# Docker Compose (tous les services)
docker compose up -d --build
```

---

## Contrainte absolue

Le code est **100% asynchrone** (`async`/`await`) du worker LiveKit jusqu'aux appels MongoDB/Redis/ChromaDB/LangGraph. Aucun appel bloquant.

# 🧠 SmartRecrut AI — Architecture des Agents (Documentation Technique & Fonctionnelle)

## Vue d'Ensemble

SmartRecrut AI est un **système multi-agents** qui automatise le recrutement de bout en bout, du scan des CVs jusqu'à l'évaluation finale du candidat.

**Nombre total d'agents : 4** (répartis entre backend orchestration, NLP/LLM et vocal)

```
                   ┌─────────────────────────────────────────────┐
                   │       1. SOURCING AGENT                    │
                   │   PDF → Gemini Structured → MongoDB +       │
                   │   ChromaDB                                  │
                   └────────────────────┬────────────────────────┘
                                        ▼
                   ┌─────────────────────────────────────────────┐
                   │       2. MATCHING AGENT                     │
                   │   all-MiniLM-L6-v2 + ChromaDB cosinus +     │
                   │   Jaccard skills → score hybride ≥ 0.60     │
                   └────────────────────┬────────────────────────┘
                                        ▼
                   ┌─────────────────────────────────────────────┐
                   │       3. RECRUTEUR AGENT (Professeur        │
                   │          Penpen) — LiveKit Vocal            │
                   │   Deepgram STT → Groq/GPT LLM → ElevenLabs  │
                   │   TTS + mémoire Redis                       │
                   └────────────────────┬────────────────────────┘
                                        ▼
                   ┌─────────────────────────────────────────────┐
                   │       4. ÉVALUATEUR RAG FEW-SHOT            │
                   │   ChromaDB eval_benchmarks → LLM → 6 scores │
                   │   → rapport MongoDB (EVALUATED)             │
                   └─────────────────────────────────────────────┘
```

---

## 📦 Les 4 Agents

| # | Agent | Rôle | Fichiers sources | Type |
|---|-------|------|------------------|------|
| 1 | **Sourcing Agent** | Extrait et structure les CVs PDF | `app/agents/sourcing_agent.py` | Agent backend (Gemini Structured Output) |
| 2 | **Matching Agent** | Calcule l'adéquation CV ↔ Fiche de Poste | `app/agents/matching_agent.py` | Agent backend (sentence-transformers + ChromaDB) |
| 3 | **Recruteur Agent (Professeur Penpen)** | Mène l'entretien vocal en temps réel | `entrypoints/worker.py`, `app/application/agent/recruteur_agent.py`, `app/config/context.py`, `app/application/agent/memory.py` | Agent vocal LiveKit |
| 4 | **Évaluateur RAG Few-Shot** | Note la transcription sur 6 axes | `app/agents/evaluation_agent.py`, `app/services/eval_rag_service.py`, `app/application/evaluation/runner.py` | Agent LLM + RAG |

---

## 🔍 Agent 1 — Sourcing Agent (`app/agents/sourcing_agent.py`)

### Rôle fonctionnel
Traduire un CV PDF brut en **données structurées propres** (nom, email, compétences, diplômes, expériences, langues…) et les indexer dans **MongoDB** (persistance) et **ChromaDB** (recherche vectorielle).

### Implémentation technique

#### Extraction PDF — stratégie en cascade

| Ordre | Moteur | Usage |
|---|---|---|
| 1 | **Gemini Structured Output** (`gemini-3.6-flash`, `google-genai`) | **Chemin unique** pour `process_pdf_cv()` — conversion de chaque page en image PNG via `pdf2image` (200 DPI), puis génération JSON structuré via `response_schema` Pydantic |
| 2 | **PyMuPDF** (`fitz`) | Texte brut pour le **RAG statique** uniquement (`extract_text_from_pdf`) |
| 3 | **pdfminer.six** | Dernier fallback de `extract_text_from_pdf` |

> **Précision clé** : `process_pdf_cv()` n'utilise **que** Gemini Structured Output. Les parseurs regex hérités ne sont utilisés que comme fallback texte-à-texte (`extract_structured_cv_from_text`) ou pour le RAG statique. Si Gemini échoue après toutes les tentatives, une `ValueError` est levée **volontairement** pour éviter de polluer MongoDB avec des données non structurées.

#### Schéma Pydantic de sortie (`CVDataSchema`)

Le schéma est passé à Gemini via `response_schema` pour garantir un JSON conforme :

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

#### Gestion des quotas / rate-limiting

- Modèle `gemini-3.6-flash` (free tier) limité à **~20 requêtes/jour**
- **Retry avec backoff exponentiel** sur les erreurs `429` / `RESOURCE_EXHAUSTED` : attend 5 s → 10 s → 20 s entre tentatives
- `max_retries=3` par appel
- Si la réponse structurée arrive en texte JSON simple (pas `response.parsed`), un **fallback de parsing** tente `json.loads` + validation Pydantic

#### Sortie convertie en `StructuredCV`

`_gemini_data_to_structured()` transforme le JSON Gemini vers la dataclass legacy `StructuredCV` :
- `experiences` : chaque objet `{poste, entreprise, duree, description}` devient un texte `"Poste : …\nEntreprise : …\nDurée : …\nDescription : …"`
- `langues` : liste de dicts `{"langue": ..., "niveau": ...}`

### Données écrites par l'agent

| Cible | Contenu |
|---|---|
| **MongoDB** (`candidats`) | `uuid`, `nom`, `email`, `telephone`, `cv_url`, `cv_filename`, `competences`, `profil`, `experience_years`, `diplomes`, `certifications`, `langues`, `centres_interet`, `localisation`, `experiences`, `created_at`, `evaluations: []` |
| **ChromaDB** (`cv_embeddings`) | `id = uuid`, embedding du `matching_text` (voir Agent 2), metadata `{nom, email, cv_url, competences, document_type}` |

### Outils & configs
- **API key** : `GOOGLE_API_KEY` dans `.env`
- **Modèle vision** : `gemini-3.6-flash`
- **Convertion PDF→image** : `poppler-utils` (binaire `pdftoppm`) + `pdf2image`
- **Normalisation texte** : `_normalize_text()` (espaces multiples → un seul, `\n{3,}` → `\n\n`)

---

## 📊 Agent 2 — Matching Agent (`app/agents/matching_agent.py`)

### Rôle fonctionnel
Mesurer l'adéquation entre le CV d'un candidat et la fiche de poste, produire un **score hybride recalibré [0.0 – 1.0]** et décider de la shortlist (**seuil ≥ 0.60**).

### Implémentation technique

#### Modèle d'embedding (singleton lazy)
```python
_MODEL = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
```
- 384 dimensions
- Chargé une seule fois en mémoire (cache global `_MODEL`)
- `normalize_embeddings=False` → les normes sont recalculées dans `_cosine_similarity()`

#### Construction du profil textuel (`build_matching_profile`)
Le texte d'embedding n'est **pas** le CV brut : c'est un **profil métier concentré** :

```
Profil: <résumé>
Compétences clés: Python, SQL, Docker, ...
Diplômes: Master … | Licence …
Certifications: … | …
Expériences professionnelles:
- Data Analyst (Entreprise): description
```

La fiche de poste subit la même transformation (`build_jd_profile_from_text`) pour aligner les formats et maximiser la similarité cosinus.

#### Score hybride recalibré (`calculate_matching_score`)

```
S_final = 0.6 × S_vec + 0.4 × S_skills
```

| Sous-score | Calcul | Constantes |
|---|---|---|
| `S_vec` (vectoriel) | Recalibrage min-max du cosinus brut : `(cos - 0.15) / (0.65 - 0.15)`, borné à [0, 1] | `COSINE_LOWER_BOUND = 0.15`, `COSINE_UPPER_BOUND = 0.65` |
| `S_skills` | Index de **Jaccard** entre compétences candidat et compétences requises : `|A ∩ B| / |A ∪ B|` | Normalisation : minuscules, retrait des parenthèses |
| Poids | 60% vectoriel + 40% compétences | `WEIGHT_VECTOR = 0.6`, `WEIGHT_SKILLS = 0.4` |

#### Extraction des compétences requises de la JD
- `_extract_skills_from_jd_text()` : détection des sections ("Compétences", "Skills", "Profil recherché", "Exigences"…) et extraction des items (splits sur virgule/puces)
- Fallback `_extract_skills_keyword_fallback()` : scan de **+60 mots-clés techniques** connus (`python`, `sql`, `docker`, `aws`, `power bi`, `communication`, …) dans le texte JD

#### Requête ChromaDB (`match_job_description`)
1. Prépare le profil JD (structuré ou texte reformaté)
2. Encode la JD avec le modèle
3. `collection.query(n_results=top_k, include=["metadatas","documents","distances","embeddings"])`
4. Pour chaque résultat :
   - Recalcule le **cosinus direct** entre l'embedding JD stocké et l'embedding de la requête (plus fiable que `distances`)
   - Si cosinus = 0 → re-encode le document stocké, puis fallback sur `1 / (1 + distance)`
   - Enrichit depuis MongoDB (`_enrich_from_mongodb()`) : résout l'`_id` MongoDB du candidat, met à jour nom/email/cv_url

#### Sortie : `MatchedCV`

```
MatchedCV(
  candidat_id: ObjectId Mongo ou uuid Chroma,
  nom, email, cv_url,
  score_cosinus: score hybride final recalibré,
  score_vectoriel: sous-score cosinus,
  score_skills: sous-score Jaccard
)
```

### Données écrites
- **MongoDB** : `matching_score`, `is_shortlisted` persistés sur le document candidat (par le graphe ET par la Phase 2 du batch SSE)
- **ChromaDB** : `upsert_cv_embedding()` stocke le `matching_text` dans `cv_embeddings` avec metadata complète

### Outils & configs
- **Modèle embeddings** : `sentence-transformers/all-MiniLM-L6-v2`
- **Base vectorielle** : ChromaDB (collection `cv_embeddings`), cloud ou local (voir `app/config/vector_db.py`)
- **Seuil shortlist** : `SHORTLIST_THRESHOLD = 0.60`
- **Environnement** : `CHROMA_HOST`, `CHROMA_API_KEY`, `CHROMA_TENANT`, `CHROMA_DATABASE` (cloud) ou `CHROMA_PERSIST_DIR` (local)

---

## 🎙️ Agent 3 — Recruteur Agent « Professeur Penpen » (LiveKit Vocal)

### Rôle fonctionnel
Mener un **entretien vocal en temps réel** avec le candidat : accueil personnalisé, questions adaptatives basées sur le CV et la fiche de poste, sauvegarde continue de la conversation, et déclenchement de l'évaluation à la fin.

### Implémentation technique

#### Pipeline temps réel (`entrypoints/worker.py`)

| Brique | Technologie | Configuration |
|---|---|---|
| **STT** (voix → texte) | Deepgram `nova-3`, langue `fr` | `DeepgramSTT(model="nova-3", language="fr")` — compatible français africain/européen |
| **LLM** (génération réponse) | Groq `llama-3.3-70b-versatile` **ou fallback** OpenAI `gpt-4o-mini` | Si `GROQ_API_KEY` manque → fallback `OpenAILLM(model="gpt-4o-mini")` |
| **TTS** (texte → voix) | ElevenLabs `eleven_turbo_v2_5`, voix `EXAVITQu4vr4xnSDxMaL` | `ElevenLabsTTS(model="eleven_turbo_v2_5", voice_id="EXAVITQu4vr4xnSDxMaL")` |
| **VAD** (détection de parole) | Silero | Chargé en `prewarm()` |
| **Transport** | LiveKit Cloud (WebRTC) | `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET` |
| **Tour de parole** | TurnHandlingOptions personnalisé | `endpointing.min_delay=1.8s`, `max_delay=3.2s`, `interruption.enabled=True`, `min_interruption_duration=0.8s` |

> **Note** : `app/infrastructure/providers/stt.py`, `tts.py`, `llm.py` contiennent les factories officielles. Le worker utilise ses propres `_build_stt()`, `_build_llm()`, `_build_tts()` (équivalents, importés en haut pour la compatibilité SDK 1.5.7).

#### Personnalité & Prompt système (`recruteur_agent.py`)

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

#### Contexte dynamique candidat (`app/config/context.py`)

`build_candidate_context(candidat_id, job_description)` exécute :

1. **MongoDB** : résolution du document par `_id` (ObjectId) → `uuid` → `email` ; récupère nom, compétences, uuid
2. **ChromaDB** : encode la JD, requête top 5 de `cv_embeddings`, recalcule le cosinus **brut** avec l'embedding du candidat cible ; construit des extraits pertinents (snippets 200 car. des top 3)
3. **Génération du prompt enrichi** (`system_prompt_enrichi`) :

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

**Performance** : préchargement global au `prewarm()` du worker (`preload_embeddings_model()`, `preload_chroma()`, `preload_mongodb()`) → objectif < 300 ms.

#### Mémoire Redis (`app/application/agent/memory.py`)

| Clé | Format | TTL |
|---|---|---|
| `interview_memory:v1:{room_name}` | JSON `{current_question_index, messages: [{role, content}]}` | 24 h, renouvelé à chaque `save()` |

- **Écriture temps réel** : handler `session.on("conversation_item_added")` enregistré **avant** le premier message → aucun message perdu
- **Normalisation des rôles** : `user/interlocuteur/candidate` → `interlocuteur` ; `assistant/agent` → `agent`
- **Reprise** : au `entrypoint()`, `InterviewMemory.load(room_name)` restaure l'historique dans le prompt LLM (`refresh_context()`)
- **Anti-double-agent** : lock Redis `SETNX agent_lock:{room_name}` **non bloquant** (TTL 1 h) — si un crash laisse un lock, l'agent démarre quand même
- **Shutdown** : flush mémoire → vérification garde anti-double → déclenchement évaluation → fermeture clients + suppression lock

#### Résolution du candidat (`resolve_candidat_doc`)
L'identifiant transporté dans le nom de salle (`recrut-{12 premiers hex de l'ObjectId}-interview`) est résolu vers le vrai document MongoDB par :
1. **ObjectId complet** (`ObjectId.is_valid`)
2. **Préfixe ObjectId** (12 hex) — via requête `$expr + $regexMatch` sur `$_id` converti en string
3. **uuid** ChromaDB
4. **email**

Cette résolution est utilisée par le worker **et** par `POST /interview/end` (via `app/api/main.py`).

### Fin d'entretien — séquence garantie

```
Candidat clique "Raccrocher" (LiveKitRoomWindow.jsx)
        │
        ▼
POST /interview/end  (backend app/api/main.py)
  ├─ resolve_candidat_doc(candidat_id)
  ├─ transcription = body.transcription (généralement vide)
  │    └─ si vide : recharge depuis Redis
  │        _load_transcript_from_redis(room_name)
  │        → GET interview_memory:v1:{room_name} → format "ROLE: contenu"
  ├─ _trigger_evaluation_if_needed(participant_identity, transcription, doc)
  │    └─ garde anti-double :
  │        decision_status == "EVALUATED" ? return False
  │        evaluation_status in ("in_progress", "done") ? return False
  │        └─ sinon : asyncio.create_task(evaluate_interaction_async(...))
  │             + $set evaluation_status = "in_progress"
  └─ $set decision_status = "INTERVIEW_COMPLETED"

(parallèlement) Worker room.disconnected → _shutdown_agent()
  └─ même garde anti-double → ne relance pas si in_progress/done
  └─ sinon : _notify_evaluate_background(candidat_id, transcription)
       └─ HTTP POST fire-and-forget (thread daemon, timeout 10s)
            → POST /orchestrator/evaluate-background
            → garde anti-double côté API + asyncio.create_task(...)
```

> **Correctif rapidité — découplage du cycle de vie LiveKit** : le worker
> n'exécute plus l'évaluation lourde dans son propre event loop (elle était
> tuée au teardown du job). Il notifie l'API Orchestrator par HTTP
> (`_notify_evaluate_background`) ; l'évaluation tourne en tâche de fond dans
> le processus API et survit au shutdown de la room. `ORCHESTRATOR_URL`
> (défaut `http://localhost:8081` ; `http://orchestrator-api:8081` en Docker).

### Outils & configs
- **Env** : `DEEPGRAM_API_KEY`, `GROQ_API_KEY` (ou `OPENAI_API_KEY`), `ELEVEN_API_KEY`, `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`, `REDIS_URL`
- **Redis** : `app/infrastructure/redis/client.py` (client async, keepalive, timeout 10 s, pool 20 connexions, `decode_responses=True`)
- **Lancement** : `python -m entrypoints.worker start`

---

## 🧠 Agent 4 — Évaluateur RAG Few-Shot (`app/agents/evaluation_agent.py`)

### Rôle fonctionnel
Noter **objectivement** la transcription de l'entretien sur **6 critères**, en comparant chaque réponse du candidat à des **cas étalonnés** (Few-Shot prompting) stockés en base vectorielle, puis persister un rapport RH complet.

### Implémentation technique

#### Flux complet

```
Transcription LiveKit (texte)
   │
   ├─ 1. ensure_benchmarks_indexed()
   │       └─ indexe data/benchmarks/eval_benchmarks.json dans ChromaDB
   │          (collection eval_benchmarks) si pas déjà fait
   │
   ├─ 2. extract_qa_pairs(transcript) → [{question, reponse}, ...]
   │       └─ parse la transcription "AGENT: ... / CANDIDAT: ..."
   │
   ├─ 3. Pour chaque paire Q/R :
   │       ├─ build_rag_context_for_question(question, top_k=3)
   │       │    └─ recherche ChromaDB des 3 cas étalonnés les plus proches
   │       ├─ _build_evaluation_prompt(question, reponse, rag_context)
   │       │    └─ [QUESTION POSÉE] + [RÉPONSE DU CANDIDAT] +
   │       │       [Cas étalonné #1/#2/#3 : question + réponse + scores + justification]
   │       ├─ ChatContext : SYSTEM_PROMPT (barème 6 critères) + prompt user
   │       └─ `llm.chat()` → JSON parsé → QuestionEvaluation
   │
   ├─ 4. Agrégation EvaluationReport.compute_averages()
   │       └─ moyennes globales des 6 critères sur toutes les questions
   │
   ├─ 5. _generate_synthese(evaluations) → LLM :
   │       └─ synthèse globale (3-5 phrases) + forces + faiblesses + recommandation
   │          ("A recruter" | "Revoir" | "Rejeter")
   │
   └─ 6. Persistance MongoDB :
          candidats.update_one(
            {"_id": candidat_oid},
            {"$push": {"evaluations": evaluation_dict},
             "$set": {decision_status: "EVALUATED",
                      evaluation_status: "done",
                      evaluation_scores: {...},
                      decision: recommandation}}
          )
```

#### Les 6 critères (note sur 10)

| Critère | Clé MongoDB | Description |
|---|---|---|
| Pertinence | `score_pertinence` | Le candidat répond-il précisément à la question ? |
| Clarté | `score_clarte` | Réponse structurée, claire, compréhensible ? |
| Cohérence | `score_coherence` | Logique et cohérente avec le profil ? |
| Maîtrise Technique | `score_maitrise_technique` | Vocabulaire technique approprié ? |
| Soft Skills | `score_soft_skills` | Compétences relationnelles démontrées ? |
| Argumentation | `score_argumentation` | Exemples concrets et justifications ? |

#### Prompt système Few-Shot (`SYSTEM_PROMPT`)
- Instructions d'évaluation comparative par rapport aux cas étalonnés
- Règles : « Si la réponse est MEILLEURE que la référence, note au-dessus ; si INFÉRIEURE, note en dessous »
- Sortie JSON strict :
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
- Extraction robuste : `_extract_json_object()` (premier `{` → dernier `}`)

#### Cas étalonnés (`data/benchmarks/eval_benchmarks.json`)

| Propriété | Valeur |
|---|---|
| Contenu | Scénarios Q/R validés manuellement par un expert RH |
| Champs du cas | `question`, `reponse`, 6 scores, `justification` |
| Indexation | `ensure_benchmarks_indexed()` → ChromaDB `eval_benchmarks`, une seule fois |
| Recherche | `build_rag_context_for_question(question, top_k=3)` → top 3 les plus similaires |

#### Résolution du candidat dans l'évaluation
`evaluate_interview(transcript, participant_identity)` résout le document via `resolve_candidat_doc()` (ObjectId / préfixe / uuid / email) — même mécanique que le worker et `/interview/end` — puis:
- Si trouvé : `$push` du rapport dans `candidats.evaluations` + `$set` des scores
- Si introuvable : `upsert=True` via l'email (candidat créé à la volée)

#### Garde anti-double (`evaluation_status`)

| Valeur | Signification | Écrit par |
|---|---|---|
| *(absent)* | Aucune évaluation lancée | — |
| `in_progress` | Évaluation en cours | `_trigger_evaluation_if_needed()` (app/api/main.py) **avant** `create_task` |
| `done` | Rapport persisté | `evaluate_interview()` **après** le `$push` MongoDB |

Les trois déclencheurs (`POST /interview/end`, le shutdown worker via
`POST /orchestrator/evaluate-background`, et `POST /orchestrator/evaluate-transcript`)
vérifient `decision_status == "EVALUATED"` ou `evaluation_status in ("in_progress", "done")`
avant de lancer la tâche → **l'évaluation n'est jamais exécutée deux fois**, quel que soit
l'ordre d'arrivée.

> **Correctif rapidité — évaluation LLM parallélisée** : dans `evaluate_interview()`,
> les paires Q/R sont évaluées **en parallèle** avec un sémaphore `EVAL_CONCURRENCY`
> (défaut `3`, configurable en env) au lieu d'être séquentielles. L'ordre des
> résultats est préservé (`asyncio.gather`) et le temps total est réduit d'un
> facteur ~3.

#### Point d'entrée unique (`app/application/evaluation/runner.py`)
- `evaluate_interaction_async(participant_identity, transcript)` → délègue à `evaluate_interview()` (backward-compatible)
- `evaluate_interaction_background(...)` → `asyncio.create_task()` ou `BackgroundTasks.add_task()`
- Quatre chemins convergent vers ce runner :
  1. `POST /interview/end`
  2. Worker `_shutdown_agent()` (room.disconnected) → `POST /orchestrator/evaluate-background` (découplé HTTP)
  3. `POST /orchestrator/evaluate-background` (appel direct depuis le worker ou tout client)
  4. `POST /orchestrator/evaluate-transcript`

### Outils & configs
- **LLM** : `build_llm()` depuis `app/infrastructure/providers/llm.py` — OpenAI `gpt-5.3-chat-latest` (même instance que l'agent vocal peut utiliser, selon environnement)
- **ChromaDB** : collection `eval_benchmarks` (même client que `cv_embeddings`)
- **MongoDB** : collection `candidats` (sous-document `evaluations`)
- **Benchmarks** : `data/benchmarks/eval_benchmarks.json`

---

## 🛠️ Orchestration transversale (LangGraph + Redis + API)

### Graphe LangGraph (`app/orchestration/graph.py`)

```
entry: node_sourcing
  → node_matching
  → should_interview (routeur conditionnel)
      ├─ node_prepare_interview → END   (score ≥ 0.60)
      └─ node_reject_candidate  → END   (score < 0.60)
```

| Nœud | Statut écrit en base | Persistance |
|---|---|---|
| `node_sourcing` | `SOURCED` | MongoDB + ChromaDB |
| `node_matching` | `MATCHED` + `matching_score` | MongoDB |
| `node_prepare_interview` | `READY_FOR_INTERVIEW` + `livekit_room` + `livekit_token`/`interview_token` | MongoDB |
| `node_reject_candidate` | `REJECTED_LOW_SCORE` | MongoDB |
| `node_evaluation` | `EVALUATED` (hors graphe, déclenché par les 3 chemins) | MongoDB |

### Endpoints d'orchestration

| Endpoint | Rôle |
|---|---|
| `POST /orchestrator/run-stream` | Pipeline batch SSE (tous les CVs scannés) |
| `POST /orchestrator/run-pipeline` | Pipeline mono-CV (upload PDF + JD) |
| `POST /orchestrator/interrupt` | Arrêt d'urgence |
| `POST /orchestrator/evaluate-transcript` | Évaluation dédiée d'une transcription |
| `GET /interview/validate/{token}` | Validation token + création room/dispatch |
| `POST /interview/end` | Fin d'entretien (recharge Redis + déclenche évaluation) |
| `GET /system/status` | Statut global + `pipeline_running` |
| `GET /candidats` | Liste candidats (polling frontend 5 s) |
| `GET /reports/download/{candidat_id}` | Rapport RH JSON |

### Fichiers de référence par agent

| Fichier | Agent(s) | Rôle |
|---|---|---|
| `app/agents/sourcing_agent.py` | Sourcing | Extraction Gemini Structured + RAG statique |
| `app/agents/matching_agent.py` | Matching | Embedding + score hybride recalibré |
| `app/agents/evaluation_agent.py` | Évaluation | RAG Few-Shot + persistance rapport |
| `app/services/eval_rag_service.py` | Évaluation | Extraction Q/R + recherche benchmarks |
| `app/config/context.py` | Vocal | Contexte dynamique candidat (MongoDB + ChromaDB) |
| `app/application/agent/recruteur_agent.py` | Vocal | Prompt 4 couches « Professeur Penpen » |
| `app/application/agent/memory.py` | Vocal | Mémoire Redis |
| `entrypoints/worker.py` | Vocal | AgentSession LiveKit + shutdown/évaluation |
| `app/api/main.py` | API | Endpoints interview + orchestration + endpoint `_load_transcript_from_redis` |
| `app/infrastructure/redis/client.py` | Tous | Client Redis async |
| `app/config/database.py` | Tous | Client Motor MongoDB + index |
| `app/config/vector_db.py` | Matching/Évaluation/Vocal | Client ChromaDB + collections `cv_embeddings`, `eval_benchmarks` |

---

## 🔄 Récapitulatif du parcours complet

```
★ DÉMARRAGE API ★
   └─ scan auto data/cvs/ + data/job_description/
        │
        ▼
AGENT 1 SOURCING (Gemini Structured Output)
   └─ MongoDB candidats + ChromaDB cv_embeddings (matching_text)
        │
        ▼
AGENT 2 MATCHING (cosinus recalibré 60% + Jaccard skills 40%)
   └─ score ≥ 0.60 → READY_FOR_INTERVIEW (room LiveKit + token JWT)
   └─ score < 0.60 → REJECTED_LOW_SCORE
        │
        ▼
AGENT 3 RECRUTEUR VOCAL (Deepgram → Groq/GPT → ElevenLabs)
   └─ contexte dynamique candidat + RAG + mémoire Redis
   └─ candidat raccroche → POST /interview/end
        │   (transcription rechargée depuis Redis si body vide)
        ▼
AGENT 4 ÉVALUATEUR RAG FEW-SHOT (ChromaDB eval_benchmarks → LLM)
   └─ 6 scores + forces/faiblesses + synthèse + recommandation
   └─ decision_status = EVALUATED, evaluation_status = done
        │
        ▼
RAPPORT RH (GET /reports/download/{candidat_id}) → FIN
```

---

## 📌 Cycle de vie des statuts

| Statut | Déclencheur | Agent impliqué |
|---|---|---|
| `SOURCED` | Fin `node_sourcing` | Sourcing |
| `MATCHED` | Fin `node_matching` | Matching |
| `READY_FOR_INTERVIEW` | `node_prepare_interview` (score ≥ 0.60) | Matching + Préparation |
| `REJECTED_LOW_SCORE` | `node_reject_candidate` (score < 0.60) | Matching |
| `INTERVIEW_COMPLETED` | `POST /interview/end` | Vocal + API |
| `EVALUATED` | `evaluate_interview()` persiste rapport | Évaluateur |

Le pipeline global reste **actif** (`pipeline_running = true`) tant qu'il existe des candidats en `READY_FOR_INTERVIEW` ou `INTERVIEW_COMPLETED` (`any_pipeline_running()` dans `app/api/main.py`).

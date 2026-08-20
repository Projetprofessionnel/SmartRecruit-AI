# SmartRecruit AI — Architecture & Fonctionnement du Système

## 1. Vue d'ensemble

SmartRecruit est un **système multi-agents d'entretien vocal automatisé** qui recrute des candidats de A à Z :

1. **Sourcing** — Extraction et structuration des CV PDF
2. **Matching** — Mise en correspondance sémantique CV ↔ fiche de poste
3. **Entretien Vocal** — Entretien temps réel via LiveKit avec l'agent **Professeur Penpen**
4. **Évaluation RAG Few-Shot** — Notation de la transcription sur 6 critères
5. **Dashboard RH** — Rapports, décisions, suivi

```
┌─────────────────────────────────────────────────────────────────────┐
│                        ENTRÉE UTILISATEUR                           │
│  (Upload CV PDF + Fiche de poste via API ou dossier data/)         │
└────────────────────────────┬────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│  1. AGENT DE SOURCING (sourcing_agent.py)                          │
│     • Extraction PDF (Gemini OCR > PyMuPDF > pdfminer)             │
│     • Structuration NLP (nom, email, compétences, diplômes...)     │
│     • Persistance MongoDB + Vectorisation ChromaDB                 │
└────────────────────────────┬────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│  2. AGENT DE MATCHING (matching_agent.py)                          │
│     • Similarité cosinus CV ↔ JD (sentence-transformers)           │
│     • Shortlist : score >= 0.60                                    │
│     • Enrichissement MongoDB (nom, email à jour)                   │
└────────────────────────────┬────────────────────────────────────────┘
                             │
                    ┌────────┴────────┐
                    ▼                  ▼
           Shortlisté ?         Rejeté (score < 0.60)
                    │                  │
                    ▼                  ▼
┌───────────────────────────┐  ┌─────────────────────────────┐
│ 3. PRÉPARATION ENTRETIEN  │  │ REJET PERSISTÉ DANS MongoDB │
│    • Création salle LiveKit│  │ (decision_status =          │
│    • Génération token JWT  │  │  REJECTED_LOW_SCORE)        │
│    • Agent Dispatch        │  └─────────────────────────────┘
│    • Statut : READY_FOR_   │
│      INTERVIEW             │
└───────────┬───────────────┘
            │
            ▼
┌─────────────────────────────────────────────────────────────────────┐
│  4. AGENT VOCAL LIVEKIT (entrypoints/worker.py + recruteur_agent)  │
│     • AgentSession : STT + LLM + TTS + VAD                         │
│     • Personnalité "Professeur Penpen"                             │
│     • Contexte RAG (CV + JD) + Mémoire Redis                      │
│     • Questions adaptatives basées sur le matching                 │
│     • Sauvegarde continue dans Redis                               │
└────────────────────────────┬────────────────────────────────────────┘
                             │ (fin de l'entretien)
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│  5. AGENT D'ÉVALUATION (evaluation_agent.py + eval_rag_service)    │
│     • Extraction des paires Q/R de la transcription                │
│     • Pour chaque question : recherche RAG ChromaDB (top 3)        │
│     • LLM évalue par comparaison Few-Shot (6 critères)             │
│     • Agrégation des scores + synthèse globale + recommandation    │
│     • Persistance MongoDB (rapport RH complet)                     │
└────────────────────────────┬────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│  6. DASHBOARD RECRUTEUR (API REST + Frontend React)                │
│     • Consultation candidats, évaluations, rapports                │
│     • Décision RH : Valider / Rejeter / En attente                 │
│     • Statut système : MongoDB, Redis, ChromaDB, LiveKit           │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 2. Les 4 Agents

### 2.1 Agent de Sourcing — `app/agents/sourcing_agent.py`

**Rôle** : Transformer un CV PDF brut en données structurées et les indexer.

**Extraction PDF** (priorité décroissante) :
1. **Gemini Vision API** (OCR IA) — capte les PDFs scannés, prioritaire
2. **PyMuPDF** (fitz) — fallback pour PDFs textuels
3. **pdfminer.six** — dernier fallback

**Structuration** (`extract_structured_cv_from_text()`) : via regex ciblées, extrait :
- Nom complet, email, téléphone, localisation
- Profil / résumé
- Compétences techniques
- Expériences professionnelles
- Diplômes et certifications
- Langues et centres d'intérêt
- Années d'expérience estimées

**Actions** :
- Upsert dans **MongoDB** (collection `candidats`)
- Vectorisation et upsert dans **ChromaDB** (collection `cv_embeddings`)

**Fichier** : `app/agents/sourcing_agent.py`

---

### 2.2 Agent de Matching — `app/agents/matching_agent.py`

**Rôle** : Mesurer l'adéquation entre le CV d'un candidat et une fiche de poste.

**Fonctionnement** :
1. Calcule la **similarité cosinus** entre les embeddings du CV et de la fiche de poste via `sentence-transformers/all-MiniLM-L6-v2`
2. Stratégie multi-niveaux :
   - **Direct** : encode les deux textes et calcule le cosinus (fiable)
   - **ChromaDB** : interroge la base vectorielle pour le score (enrichi MongoDB)
   - **Combiné** : 70% direct + 30% ChromaDB pour lisser
3. Seuil de **shortlist** : score >= 0.60

**Enrichissement MongoDB** : récupère les données les plus récentes (nom, email, cv_url) pour chaque candidat matché.

**Fichiers** : `app/agents/matching_agent.py`, `app/config/vector_db.py`

---

### 2.3 Agent Vocal — `entrypoints/worker.py` + `app/application/agent/recruteur_agent.py`

**Rôle** : Mener l'entretien vocal en direct avec le candidat.

**Stack temps réel** :
- **STT** : Deepgram (nova-3, français) — reconnaissance vocale
- **LLM** : Groq Llama-3.3-70B (ou fallback GPT-4o-mini) — génération de réponses
- **TTS** : ElevenLabs (turbo_v2_5, voix "Bella") — synthèse vocale
- **VAD** : Silero — détection de fin de phrase
- **Transport** : LiveKit Cloud — WebRTC temps réel

**Personnalité "Professeur Penpen"** (`recruteur_agent.py`) :
- Prompt système avec identité, ton (vouvoiement, courtois camerounais)
- Structure d'entretien : accueil → technique → mise en situation → conclusion
- Contrainte : réponses courtes, une question à la fois (fluidité vocale)

**Contexte RAG dynamique** (`make_system_prompt()`) :
1. Prompt de base (personnalité)
2. Contexte dynamique candidat (depuis MongoDB + ChromaDB via `config/context.py`)
3. RAG statique (CV brut + fiche de poste)
4. Historique Redis (mémoire de conversation)

**Mémoire** (`app/application/agent/memory.py`) :
- Sauvegarde continue de chaque message dans Redis
- TTL de 24h par session
- Reprise possible en cas de reconnexion

**Shutdown** :
- Sauvegarde finale de la mémoire Redis
- Déclenchement de l'évaluation RAG Few-Shot **par HTTP fire-and-forget**
  vers l'API Orchestrator (`POST /orchestrator/evaluate-background`) — l'évaluation
  lourde ne s'exécute plus dans le cycle de vie de la room LiveKit, elle tourne en
  tâche de fond côté API et survit au teardown du job (correctif rapidité ;
  `ORCHESTRATOR_URL`, défaut `http://localhost:8081`)
- Nettoyage du lock Redis

**Fichiers** : `entrypoints/worker.py`, `app/application/agent/recruteur_agent.py`, `app/application/agent/memory.py`, `app/config/context.py`, `app/infrastructure/providers/context.py`

---

### 2.4 Agent d'Évaluation RAG Few-Shot — `app/agents/evaluation_agent.py`

**Rôle** : Noter objectivement la transcription de l'entretien sur 6 critères en se référant à des cas étalonnés.

**Architecture** (remplace l'ancien modèle supervisé `.pkl`) :

```
Transcription LiveKit
   │
   ├─ extract_qa_pairs() → [{question, reponse}, ...]
   │
   ├─ Pour chaque question :
   │     │
   │     ├─ search_similar_cases(question) → ChromaDB top 3
   │     │     (collection eval_benchmarks, vectorisé par sentence-transformers)
   │     │
   │     ├─ Construction du prompt Few-Shot :
   │     │     [Question posée]
   │     │     [Réponse du candidat]
   │     │     [Cas étalonné #1 : question + réponse + scores + justification]
   │     │     [Cas étalonné #2 : ...]
   │     │     [Cas étalonné #3 : ...]
   │     │     [Consigne : compare et note]
   │     │
   │     └─ LLM (via build_llm, même instance que l'agent vocal)
   │           → JSON : {score_pertinence, score_clarte, score_coherence,
   │                     score_maitrise_technique, score_soft_skills,
   │                     score_argumentation, commentaire, forces, faiblesses}
   │
   ├─ Agrégation EvaluationReport :
   │     moyennes globales des 6 critères sur toutes les questions
   │
   ├─ LLM génère synthèse globale + recommandation (A recruter / Revoir / Rejeter)
   │
   └─ Persistance MongoDB :
         {id, scores, forces, faiblesses, synthese, decision,
          transcription_complete, evaluations_detail: [{question, reponse, scores}]}
```

**Base de cas étalonnés** — `data/benchmarks/eval_benchmarks.json` :
- 10 scénarios validés manuellement par un expert RH
- Chaque scénario : question, réponse de référence, scores (6 critères), justification
- Vectorisés dans ChromaDB (collection `eval_benchmarks`) au premier appel

**6 critères d'évaluation** :
| Critère | Description |
|---------|-------------|
| Pertinence | Le candidat répond-il précisément à la question ? |
| Clarté | La réponse est-elle structurée et compréhensible ? |
| Cohérence | La réponse est-elle logique et cohérente avec le profil ? |
| Maîtrise Technique | Vocabulaire technique approprié ? |
| Soft Skills | Compétences relationnelles démontrées ? |
| Argumentation | Exemples concrets et justifications ? |

**Fichiers** : `app/agents/evaluation_agent.py`, `app/services/eval_rag_service.py`, `data/benchmarks/eval_benchmarks.json`

---

## 3. Orchestration

### 3.1 Pipeline LangGraph — `app/orchestration/graph.py`

Le pipeline linéaire est géré par un **StateGraph** LangGraph avec 5 nœuds :

```
node_sourcing → node_matching → should_interview (routeur)
                                     │
                          ┌──────────┴──────────┐
                          ▼                     ▼
              node_prepare_interview    node_reject_candidate
                          │                     │
                          ▼                     ▼
                         END                   END
```

**État** (`RecruitmentState`) : TypedDict contenant :
- `candidat_id`, `email`, `nom`
- `cv_text`, `job_description`
- `matching_score`, `is_shortlisted`
- `room_name`, `livekit_token`, `interview_token`
- `transcript`, `evaluation_scores`
- `decision_status`, `error`

**Activé via** :
- **SSE** (`POST /orchestrator/run-stream`) — pipeline automatique pour tous les CVs scannés
- **API** (`POST /orchestrator/run-pipeline`) — pipeline mono-CV avec upload manuel
- **Graph** (`get_recruitment_graph().ainvoke()`) — appel direct depuis le code

### 3.2 Évaluation Déclenchée Séparément

`node_evaluation` n'est **pas chaîné automatiquement** après l'entretien. Il est déclenché par :

1. **Worker** `entrypoints/worker.py` — dans `_shutdown_agent()` à la déconnexion du
   candidat : il envoie la transcription par **HTTP fire-and-forget** à
   `POST /orchestrator/evaluate-background` (correctif rapidité : l'évaluation
   lourde ne bloque plus le shutdown LiveKit et survit au teardown de la room)
2. **API** `POST /interview/end` — signalé par le frontend
3. **API** `POST /orchestrator/evaluate-background` — endpoint arrière-plan qui
   marque `evaluation_status=in_progress` puis lance la tâche asynchrone
4. **API** `POST /orchestrator/evaluate-transcript` — endpoint dédié

Tous ces chemins convergent vers `runner.py` → `evaluation_agent.evaluate_interview()`. Depuis ce correctif, les paires Q/R sont évaluées **en parallèle** (`EVAL_CONCURRENCY`, défaut 3) au lieu d'être séquentielles, ce qui réduit le temps d'évaluation d'un facteur ~3.

### 3.3 Services Partagés

| Service | Fichier | Rôle |
|---------|---------|------|
| MongoDB | `app/config/database.py` | Persistance candidats, évaluations, shortlists |
| ChromaDB | `app/config/vector_db.py` | Base vectorielle (client singleton, collections multiples) |
| Redis | `app/infrastructure/redis/client.py` | Mémoire conversation + locks anti-double-agent |
| LLM | `app/infrastructure/providers/llm.py` | Factory du LLM (GPT-5.3) |

---

## 4. Points d'Entrée

**Une seule API REST tourne sur le port 8081** : `app/api/main.py`. Elle
contient désormais TOUTES les routes consommées par le frontend —
`/system/status`, `/system/refresh-scan`, `/candidats`,
`/orchestrator/run-stream`, `/orchestrator/interrupt`,
`/orchestrator/run-pipeline`, `/orchestrator/evaluate-transcript`,
`/orchestrator/evaluate-background`, `/interview/validate/{token}`,
`/interview/end`, `/reports/download/{candidat_id}` — et son router
`/orchestrator` est inclus via `app.include_router(router)`.

| Port | Fichier | Description |
|------|---------|-------------|
| **8081** | `app/api/main.py` | API unique : orchestration + candidats + statut + interview + évaluation + rapports |
| **6080** | `entrypoints/token_server.py` | Serveur de jetons LiveKit + interface web statique |
| **—** | `entrypoints/worker.py` | Worker LiveKit (agent vocal, CLI) |

> ⚠️ `entrypoints/api.py` (API REST héritée : `/sourcing/process-cv`,
> `/sourcing/match`, `/reports/{evaluation_id}/decision`) est une **alternative**
> et ne doit **pas** être lancé en parallèle sur le même port 8081 (conflit de
> binding). `app.api.main` suffit au fonctionnement complet du dashboard.

---

## 5. Data Flow Complet

```
1. CV PDF déposé dans data/cvs/ (ou uploadé via API)
       │
2. Pipeline : sourcing → matching → shortlist ou rejet
       │
3. Si shortlisté : room LiveKit créée + token JWT + agent dispatch
       │
4. Candidat rejoint la room → AgentSession démarre
       │
5. Professeur Penpen mène l'entretien (STT → LLM → TTS)
       │   └─ sauvegarde continue dans Redis
       │
6. Fin d'entretien → transcription complète → shutdown agent
       │
7. Runner déclenche evaluate_interview()
       │
8. Pour chaque paire Q/R : recherche ChromaDB top 3 → LLM Few-Shot → scores
       │
9. Agrégation → synthèse → recommandation → MongoDB
       │
10. Recruteur consulte le dashboard → prend une décision
```

---

## 6. Diagramme des Dépendances

```
entrypoints/worker.py (LiveKit Agent)
  ├── app/application/agent/recruteur_agent.py
  │     ├── app/config/context.py (CandidateDynamicContext)
  │     └── app/application/agent/memory.py (InterviewMemory → Redis)
  │
  └── app/application/evaluation/runner.py
        └── app/agents/evaluation_agent.py
              ├── app/services/eval_rag_service.py
              │     ├── app/config/vector_db.py (ChromaDB)
              │     └── data/benchmarks/eval_benchmarks.json
              └── app/infrastructure/providers/llm.py (GPT-5.3)

app/api/main.py (API Orchestrator)
  ├── app/orchestration/graph.py (LangGraph pipeline)
  │     ├── app/agents/sourcing_agent.py
  │     ├── app/agents/matching_agent.py
  │     │     ├── app/config/vector_db.py (ChromaDB)
  │     │     └── app/config/database.py (MongoDB)
  │     └── app/config/auto_scan.py
  └── app/config/database.py

entrypoints/api.py (API REST)
  └── app/agents/sourcing_agent.py (process-cv)
  └── app/agents/matching_agent.py (match)
  └── app/models/schemas.py
```

---

## 7. Configuration Requise

### Variables d'environnement (.env)

```env
# LiveKit Cloud
LIVEKIT_URL=wss://<votre-projet>.livekit.cloud
LIVEKIT_API_KEY=<clé API>
LIVEKIT_API_SECRET=<secret API>

# OpenAI (pour le LLM de l'agent vocal et d'évaluation)
OPENAI_API_KEY=<clé OpenAI>

# MongoDB
MONGODB_URI=mongodb://root:example@mongodb:27017/recrutement

# Gemini Vision (OCR CV)
GOOGLE_API_KEY=<clé Gemini>

# Groq (fallback LLM vocal)
GROQ_API_KEY=<clé Groq>
```

### Infrastructures

- **MongoDB** (Motor) — données persistantes
- **Redis** — mémoire de conversation
- **ChromaDB** — base vectorielle (embeddings CV + benchmarks)
- **LiveKit Cloud** — transport vocal WebRTC
- **Docker** (optionnel) — conteneurisation complète

---

## 8. Commandes de Démarrage

```bash
# 1. API unique (orchestration + candidats + statut + interview + évaluation + rapports)
python -m app.api.main

# 2. Serveur de jetons LiveKit (port 6080)
python -m entrypoints.token_server

# 3. Worker vocal LiveKit (CLI — rejoint automatiquement les rooms)
python -m entrypoints.worker start
```

---

## 9. Résumé des Fichiers Clés

| Fichier | Rôle | Agent |
|---------|------|-------|
| `app/agents/sourcing_agent.py` | Extraction + structuration CV PDF | Sourcing |
| `app/agents/matching_agent.py` | Similarité cosinus CV ↔ JD | Matching |
| `app/agents/evaluation_agent.py` | Évaluation RAG Few-Shot post-entretien | Évaluation |
| `app/services/eval_rag_service.py` | Service RAG : benchmarks ChromaDB + extraction Q/R | Évaluation |
| `app/orchestration/graph.py` | Graphe LangGraph (sourcing → matching → interview/rejet) | Orchestrateur |
| `entrypoints/worker.py` | Agent vocal LiveKit (STT+LLM+TTS) | Vocal |
| `app/application/agent/recruteur_agent.py` | Personnalité Professeur Penpen | Vocal |
| `app/application/agent/memory.py` | Mémoire Redis | Vocal |
| `app/config/context.py` | Contexte dynamique candidat (MongoDB+ChromaDB) | Vocal |
| `app/config/vector_db.py` | Client singleton ChromaDB + résolution collection | Tous |
| `app/config/database.py` | Client singleton MongoDB | Tous |
| `app/application/evaluation/runner.py` | Point d'entrée évaluation (backward-compatible) | Évaluation |
| `app/models/schemas.py` | Schémas Pydantic (Candidat, Évaluation) | Tous |
| `app/api/main.py` | API orchestration + système + interview | API |
| `entrypoints/api.py` | API REST données + rapports | API |
| `data/benchmarks/eval_benchmarks.json` | 10 scénarios étalonnés pour le RAG Few-Shot | Évaluation |

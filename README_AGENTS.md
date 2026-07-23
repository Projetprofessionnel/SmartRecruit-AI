# 🧠 SmartRecrut AI — Architecture des Agents & Parcours d'Exécution

## Vue d'Ensemble

SmartRecrut AI est un **système multi-agents** qui automatise le recrutement de bout en bout, du scan des CVs jusqu'à l'évaluation finale du candidat.

**Nombre total d'agents : 4** (répartis entre backend orchestration, NLP et vocal)

---

## 📦 Les 4 Agents

| # | Agent | Rôle | Technologie | Type |
|---|-------|------|-------------|------|
| 1 | **Sourcing Agent** | Extrait et structure les CVs PDF | Python (PyMuPDF, regex) | Agent backend |
| 2 | **Matching Agent** | Calcule la similarité CV ↔ Fiche de Poste | sentence-transformers, ChromaDB | Agent backend |
| 3 | **Recruteur Agent (Professeur Penpen)** | Mène l'entretien vocal en temps réel | LiveKit Agents (STT + LLM + TTS) | Agent vocal |
| 4 | **Évaluateur ML** | Note la transcription sur 6 axes | Scikit-learn / Heuristique | Agent ML |

---

## 🔄 Le Parcours Complet d'un Candidat

```
                    ★ DÉPART ★
                        │
                        ▼
    ┌───────────────────────────────────┐
    │     1. AUTO-SCAN DES DOSSIERS     │
    │   data/cvs/  +  data/job_description/ │
    │   Au démarrage de l'API FastAPI    │
    └───────────────────────────────────┘
                        │
                        ▼
    ╔═══════════════════════════════════╗
    ║   PIPLELINE LANGGRAPH (8 étapes)  ║
    ║   Orchestré par POST /orchestrator/ ║
    ║   run-stream (SSE temps réel)     ║
    ╚═══════════════════════════════════╝
                        │
       ┌────────────────┴────────────────┐
       │                                 │
       ▼                                 ▼
┌──────────────────┐           ┌──────────────────┐
│  Agent Sourcing  │           │  Agent Sourcing  │
│  ╾ parse le PDF  │           │  ╾ parse le PDF  │
│  ╾ extrait nom,  │           │  ╾ extrait nom,  │
│    email, comp.  │           │    email, comp.  │
│  ╾ MongoDB +     │           │  ╾ MongoDB +     │
│    ChromaDB      │           │    ChromaDB      │
└──────┬───────────┘           └──────┬───────────┘
       │                             │
       ▼                             ▼
┌──────────────────┐           ┌──────────────────┐
│  Agent Matching  │           │  Agent Matching  │
│  ╾ calcule score │           │  ╾ calcule score │
│    cosinus       │           │    cosinus       │
│  ╾ >= 0.60 ?     │           │  ╾ >= 0.60 ?     │
└──────┬───────────┘           └──────┬───────────┘
       │                             │
       └─────────┬───────────────────┘
                 │
                 ▼
          ╔══════════════╗
          ║  ROUTEUR     ║
          ║  should_     ║
          ║  interview   ║
          ╚══════════════╝
           │          │
           │          │ score < 0.60
           │          ▼
           │  ┌──────────────────┐
           │  │  Agent Rejet     │
           │  │  ╾ decision =    │
           │  │    REJECTED_    │
           │  │    LOW_SCORE    │
           │  │  ╾ MongoDB mis  │
           │  │    à jour       │
           │  └──────────────────┘
           │          │
           │          ▼
           │        ★ FIN ★
           │
           │
 score ≥ 0.60
           │
           ▼
  ┌────────────────────┐
  │  Agent Préparation  │
  │  d'Entretien        │
  │  ╾ décision =       │
  │    READY_FOR_       │
  │    INTERVIEW        │
  │  ╾ génère salle     │
  │    LiveKit          │
  │  ╾ génère token     │
  │    JWT              │
  │  ╾ lien =           │
  │    /interview/:token│
  │  ╾ MongoDB mis à    │
  │    jour             │
  └────────────────────┘
           │
           ▼
  ┌────────────────────┐
  │  ENTRETIEN VOCAL    │
  │  via LiveKit WebRTC │
  │                     │
  │  Agent Recruteur    │
  │  (Professeur        │
  │   Penpen) :         │
  │  ╾ STT (Deepgram)   │
  │  ╾ LLM (Groq)       │
  │  ╾ TTS (Cartesia)   │
  │                     │
  │  Frontend :         │
  │  /interview/:token  │
  │  ou /room?token=    │
  └────────┬────────────┘
           │
           ▼
  ┌────────────────────┐
  │  FIN D'ENTRETIEN    │
  │  POST /interview/end│
  │  ╾ déclenche        │
  │    évaluation       │
  │  ╾ décision =       │
  │    INTERVIEW_       │
  │    COMPLETED        │
  └────────┬────────────┘
           │
           ▼
  ┌────────────────────┐
  │  Agent Évaluateur   │
  │  ML (6 axes) :      │
  │  ╾ Pertinence       │
  │  ╾ Clarté           │
  │  ╾ Cohérence        │
  │  ╾ Maîtrise tech.   │
  │  ╾ Soft skills      │
  │  ╾ Argumentation    │
  │  ╾ Forces &         │
  │    Faiblesses       │
  │  ╾ Synthèse         │
  │  ╾ stocké dans      │
  │    MongoDB           │
  └────────┬────────────┘
           │
           ▼
  ┌────────────────────┐
  │  RAPPORT RH        │
  │  GET /reports/     │
  │  download/{id}     │
  │  ╾ JSON complet    │
  │  ╾ téléchargeable  │
  └────────────────────┘
           │
           ▼
         ★ FIN ★
```

---

## 🔁 Séquençage Détaillé

### Phase 1 : Démarrage (automatique au `docker compose up`)

```
Lancement de l'API FastAPI (port 8081)
        │
        ▼
Connexion MongoDB + création des index
        │
        ▼
Scan des dossiers locaux :
  ├── data/cvs/           → lit les fichiers .pdf et .txt
  └── data/job_description/ → lit les fichiers .txt, .pdf, .md
        │
        ▼
Cache du résultat dans _last_scan
        │
        ▼
API prête sur http://localhost:8081
```

### Phase 2 : Pipeline Sourcing → Matching (déclenché par le bouton "Lancer le recrutement")

```
Frontend clique "Lancer le Recrutement Automatique"
        │
        ▼
POST /orchestrator/run-stream
        │
        ▼
Flux SSE (Server-Sent Events) : text/event-stream
        │
        ├── event: start          → {total_cvs, cv_files, job_description}
        │
        ├── event: node_sourcing  → {status: "running"}
        │   Agent Sourcing :
        │     ├── Extrait le texte du PDF (PyMuPDF)
        │     ├── Structure le CV (nom, email, compétences)
        │     ├── Enregistre dans MongoDB (collection candidats)
        │     ├── Vectorise dans ChromaDB (collection cv_embeddings)
        │     └── {status: "completed", candidat_id, nom, email}
        │
        ├── event: node_matching  → {status: "running"}
        │   Agent Matching :
        │     ├── Vectorise la fiche de poste (sentence-transformers)
        │     ├── Interroge ChromaDB (similarité cosinus)
        │     ├── Enrichit depuis MongoDB
        │     └── Calcule le matching_score
        │
        ├── [si score ≥ 0.60]
        │   ├── event: node_prepare_interview → {status: "running"}
        │   │   Agent Préparation d'Entretien :
        │   │     ├── Génère un nom de salle LiveKit unique
        │   │     ├── Crée un token JWT (livekit_api)
        │   │     ├── Persiste dans MongoDB (decision_status = READY_FOR_INTERVIEW)
        │   │     └── {status: "completed", room_name, livekit_token}
        │   │
        │   └── event: node_matching → {status: "shortlisted", matching_score, livekit_token}
        │
        └── [si score < 0.60]
            └── event: node_matching → {status: "rejected", matching_score}
```

### Phase 3 : Entretien Vocal LiveKit

```
Candidat clique sur le lien (ex: http://localhost:8081/interview/TOKEN)
        │
        ▼
GET /interview/validate/{token}
        │
        ├── Vérifie le token dans MongoDB
        ├── Retourne candidat_id, nom, email, livekit_token, room_name
        └── {valid: true}
        │
        ▼
Page d'accueil (InterviewRoom.jsx) avec avatar Professeur Penpen
        │
        ▼
Clic "Rejoindre le salon virtuel"
        │
        ▼
Connexion WebRTC à LiveKit
        │
        ▼
Worker LiveKit (entrypoints/worker.py) :
        │
        ├── 1. PREWARM (au démarrage du worker) :
        │      ├── Charge VAD Silero
        │      ├── Précharge sentence-transformers
        │      ├── Initialise ChromaDB
        │      └── Initialise MongoDB
        │
        └── 2. ENTRYPOINT (quand le candidat rejoint la room) :
               │
               ├── Attend le participant
               ├── Extrait candidat_id (métadonnées room → participant → env)
               ├── Charge RAG statique (CV + JD depuis data/)
               ├── Construit contexte dynamique (MongoDB + ChromaDB)
               │   └── build_candidate_context() :
               │        ├── Récupère nom, compétences depuis MongoDB
               │        ├── Calcule score cosinus depuis ChromaDB
               │        └── Génère prompt système enrichi
               ├── Restaure mémoire Redis (historique)
               ├── Lance pipeline sourcing+matching (non bloquant)
               ├── Crée RecruteurAgent avec tout le contexte
               │   └── Fusionne dans le system prompt :
               │        ├── Identité (Professeur Penpen)
               │        ├── CV + Fiche de poste (RAG)
               │        ├── Contexte dynamique candidat (score, compétences)
               │        └── Historique d'entretien (Redis)
               ├── Démarre session AgentSession (STT + LLM + TTS)
               │   └── Deepgram → Groq/Llama-3 → Cartesia
               └── Génère accueil personnalisé
```

### Phase 4 : Évaluation ML

```
Candidat quitte la salle (clic "Raccrocher")
        │
        ▼
POST /interview/end
        │
        ├── {candidat_id, transcription, livekit_token}
        │
        ├── Déclenche evaluate_interaction_async() en arrière-plan
        │
        └── Évaluation hybride :
             │
             ├── 1. LLM (Groq/Llama-3) :
             │      ├── score_pertinence (0-10)
             │      ├── score_clarte (0-10)
             │      ├── score_coherence (0-10)
             │      └── commentaires_ia
             │
             ├── 2. Agent Évaluateur ML (CustomMLEvaluator) :
             │      ├── score_pertinence (0-10)
             │      ├── score_clarte (0-10)
             │      ├── score_coherence (0-10)
             │      ├── score_maitrise_technique (0-10)
             │      ├── score_soft_skills (0-10)
             │      ├── score_argumentation (0-10)
             │      ├── forces (liste)
             │      ├── faiblesses (liste)
             │      └── synthèse (texte)
             │
             └── 3. Fusion + Persistance MongoDB :
                    └── $push dans candidats.evaluations
```

### Phase 5 : Consultation des Rapports

```
Recruteur sur le tableau de bord
        │
        ▼
Tableau des candidats (CandidatesTable.jsx)
        │
        ├── Statut : SOURCED / MATCHED / READY_FOR_INTERVIEW / EVALUATED / REJECTED_LOW_SCORE
        ├── Score de matching
        ├── Bouton "Rapport" → GET /reports/download/{id}
        │   └── JSON : profil + 6 scores + forces/faiblesses/synthèse
        └── Bouton "Visio" → /room?token=...&candidat_id=...
            └── Ouvre LiveKitRoomWindow avec le token
```

---

## 🧩 Dépendances entre Agents

```
Agent Sourcing ──────┐
                     ├──→ Agent Matching ──→ Routeur ──→ Agent Préparation Entretien
Agent Matching ──────┘                              │
                                                    └──→ Agent Rejet
                                                           │
                                                           ▼
                                                         FIN

Agent Recruteur (vocal) ←── LiveKit WebRTC ←── Token JWT
         │
         ▼
Agent Évaluateur ML ←── POST /interview/end (transcription)
         │
         ▼
Rapport RH (GET /reports/download/{id})
```

---

## 🚦 États du Pipeline (cycle de vie d'un candidat)

| État | Signification | Déclencheur |
|------|---------------|------------|
| `SOURCED` | CV parsé, stocké MongoDB + ChromaDB | Fin du nœud `node_sourcing` |
| `MATCHED` | Score de similarité calculé | Fin du nœud `node_matching` |
| `READY_FOR_INTERVIEW` | Salle LiveKit prête, token généré | Nœud `node_prepare_interview` (score ≥ 0.60) |
| `REJECTED_LOW_SCORE` | Candidat non retenu | Nœud `node_reject_candidate` (score < 0.60) |
| `INTERVIEW_COMPLETED` | Entretien terminé, évaluation en cours | `POST /interview/end` |
| `EVALUATED` | Évaluation ML terminée, rapport disponible | `node_evaluation` |

---

## 📊 Résumé Visuel

```
DÉMARRAGE AUTO → SOURCING → MATCHING → [≥ 0.60] → INTERVIEW → ÉVALUATION → RAPPORT
                                        → [< 0.60] → REJET → FIN
```

Le processus commence **automatiquement au démarrage** de l'API FastAPI avec le scan des dossiers `data/cvs/` et `data/job_description/`. Chaque CV trouvé peut être traité via le pipeline orchestré par LangGraph. Le pipeline complet va du scan des CVs jusqu'à la génération du rapport RH, en passant par l'entretien vocal en temps réel avec **Professeur Penpen**.

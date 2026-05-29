# AI Recruiter Agent (LiveKit) — Architecture “services” sous Docker

## Résumé
Ce projet est un worker **LiveKit Agent** qui gère un flux vocal (STT → LLM → TTS).  
Pour le rendre plus robuste et professionnel, nous avons opté pour une architecture multi-services :
- ajouté **PostgreSQL** (stockage persistant) et **Redis** (mémoire/état/cache) en services Docker distincts,
- découpé le code Python en modules (STT/LLM/TTS/turn handling/personnalité),
- préparé une **couche d’évaluation** (pertinence/clarté) pensée pour être “low latency” (non activée pour ne pas casser le comportement existant),
- durci la gestion des secrets côté repo (ignorer `.env` + fournir `.env.example`).
- ajouté une personnalisation avancée du recruteur via un `RECRUTEUR_SYSTEM_PROMPT` (identité “Amine”, ton camerounais, structure d’entretien).
- ajouté une **API REST FastAPI** (port 8000) pour consulter les candidats et les scores d'évaluation.
- ajouté un **Serveur de Jetons & Interface Web** (port 8001) permettant aux candidats de passer l'entretien directement depuis leur navigateur.
- renforcé l’ordre de l’introduction côté code : **salutation → présentation de l’identité (Professeur Penpen) → demande au candidat de se présenter**.
- ajouté une fonctionnalité RAG “Long Context” : injection directe du **CV** et de la **fiche de poste** dans le prompt système.
  - Priorité : `data/cv.pdf` + `data/job_description.pdf`
  - Fallback : `data/cv.txt` + `data/job_description.txt`

---

## Mises à jour effectuées

### 1) `docker-compose.yml` : services distincts (micro-services Docker)
**Avant :**
- un seul service `app` (agent)

**Maintenant :**
- `app` : worker LiveKit (agent vocal)
- `postgres` : service PostgreSQL avec volume persistant `pg_data`
- `api` : API REST de consultation des données (Port 8000)
- `token-server` : Serveur de jetons LiveKit + Interface Web statique (Port 8001)
- `redis` : service Redis avec volume persistant `redis_data`
- réseau Docker dédié `internal` pour isoler les communications internes

> Important : l’agent (`app`) utilise désormais **Redis pour la mémoire textuelle** (historique + métadonnées) afin de permettre la reprise d’un candidat par `room_name`.
>
> PostgreSQL reste à intégrer (la persistance “évaluation” est encore laissée en commentaire).
>
> Aucune logique audio n’est stockée dans Redis (uniquement texte + index).

Fichier concerné :
- `docker-compose.yml`
- `app/main.py` (chargement + persistance mémoire Redis au fil des tours)

---

### 2) Modularité Python et Points d'Entrée
Pour réduire le couplage “tout dans `main.py`” et préparer un futur découpage en services applicatifs, la logique a été isolée :

- `app/config/stt.py`  
  - `build_stt()` : STT Deepgram
- `app/config/llm.py`  
  - `build_llm()` : LLM (openai/gpt-5.3-chat-latest)
- `app/config/tts.py`  
  - `build_tts()` : TTS Cartesia
- `app/config/turn_handling.py`  
  - `build_turn_handling()` : VAD/endpointing/interruption/preemptive TTS
- `app/agent/recruteur_agent.py`  
  - `RecruteurAgent` : personnalité/instructions

**Points d'entrée (Entrypoints) :**
Les scripts de lancement ont été regroupés dans le dossier `entrypoints/` pour distinguer les rôles :
- `entrypoints/worker.py` : Agent vocal LiveKit.
- `entrypoints/api.py` : API de consultation des données.
- `entrypoints/token_server.py` : Serveur de jetons et interface candidat.

---

### 3) API REST & Modèles (FastAPI)
Un service dédié (`api`) permet désormais d'exposer les données stockées dans PostgreSQL :
- **Modèles ORM** : Utilisation de SQLAlchemy 2.0 (async) avec relations entre `Candidat` et `Evaluation`.
- **Validation Pydantic** : Modèles de réponse stricts pour garantir l'intégrité des données envoyées au client.
- **Endpoints** :
  - `GET /candidats` : Liste tous les candidats inscrits.
  - `GET /candidats/{id}/evaluations` : Liste les sessions d'entretien d'un candidat.
  - `GET /evaluations/{id}` : Détails complets d'une évaluation (scores, transcription, commentaires IA).

Fichiers concernés :
- `entrypoints/api.py`
- `app/models/candidat.py`
- `app/models/evaluation.py`

---

### 4) Interface Candidat (Web SDK)
Le service `token-server` expose une interface web minimaliste pour le recrutement :
- **Endpoint `/token`** : Génère un `AccessToken` LiveKit sécurisé à partir des secrets API.
- **Interface HTML/JS** : Située dans `app/static/`, elle utilise le SDK LiveKit via CDN pour connecter le candidat à la salle et activer son microphone.
- **CORS** : Configuré pour autoriser les appels depuis le navigateur.

Fichiers concernés :
- `entrypoints/token_server.py`
- `app/static/index.html` & `app/static/script.js`

---

### 5) Couche d’évaluation (pertinence / clarté) séparée du flux vocal
Ajout d’une évaluation “slow path” **non bloquante** et maintenant **branchée** sur PostgreSQL.

- `app/evaluation/runner.py`
  - `evaluate_interaction_async(participant_identity, transcript)` :
    1) Appelle le client LLM via `app/config/llm.py` pour analyser la transcription
    2) Exige un JSON contenant :
       - `score_pertinence`
       - `score_clarte`
       - `score_coherence`
       - `commentaires_ia`

       > Format recommandé pour `commentaires_ia` :
       > - un court résumé des points clés
       > - une recommandation au format `Decision: A recruter / Revoir / Rejeter`

    3) Parse le JSON puis insère en base :
       - upsert/lookup `Candidat` (table `candidats`) par `email` (`participant_identity`)
       - insertion d’une ligne `Evaluation` (table `evaluations`) liée au `candidat_id`
  - `evaluate_interaction_background(...)` :
    - exécute l’évaluation en tâche de fond (sans bloquer STT/LLM/TTS)

#### Schéma DB et modèles ORM
Le schéma est conforme à `postgres/init/init.sql` et gère les UUID avec :
`sqlalchemy.dialects.postgresql.UUID`.

- `app/models/candidat.py`
  - correspond à la table `candidats`
- `app/models/evaluation.py`
  - correspond à la table `evaluations`
  - `ForeignKey(candidat_id)` avec `ON DELETE/UPDATE CASCADE`
- `app/infrastructure/db.py`
  - SQLAlchemy async engine + sessionmaker via `DATABASE_URL` (asyncpg)
  
**Note latence :**
- l’évaluation est faite dans un slow path (tâche background) pour ne pas impacter le flux vocal principal.

---

### 6) Gestion des secrets
- Ajout de `.gitignore` pour empêcher de commiter `.env`
- Ajout de `.env.example` (valeurs par défaut pour faciliter le setup)

Fichiers concernés :
- `.gitignore`
- `.env.example`

---

## Architecture de communication
- Le **Candidat** se connecte via le port 8001 (Interface Web).
- L'**Interface Web** demande un jeton au `token-server` pour rejoindre la Room.
- L'**Agent Vocal** (`app`) détecte l'entrée du candidat et lance l'entretien.
- Les résultats sont consultables par les RH via l'**API** sur le port 8000.

---

## Commandes Docker recommandées

### Build
```bash
docker build --no-cache -t ai-recruiter-agent .
```

### Run (avec variables depuis `.env`)
Comme ton `Dockerfile` exécute `python app/main.py start`, la commande la plus sûre est :
```bash
docker run --rm -it --env-file .env ai-recruiter-agent python -m app.main start
```

⚠️ Je déconseille `dev` tant que `cli.run_app(...)` n’a pas été confirmé pour gérer ce mode.

---

## Structure (conceptuelle)
- **app** (worker LiveKit) : orchestration STT → LLM → TTS
- **postgres** : futur stockage d’évaluations / conversations / historique
- **redis** : **mémoire texte** (historique d’entretien + métadonnées) — utilisé pour reprise d’un candidat par `room_name`

---

## Prochaines étapes (optionnelles)
1. Brancher la couche `evaluation` en *background* après chaque interaction (toujours sans bloquer TTS).
2. Mettre en place la persistance Postgres/Redis côté `evaluation/runner.py`.
3. Ajouter un schéma DB (tables) pour stocker pertinence/clarté, et l’historique conversation.
4. (Optionnel) Splitter davantage côté runtime si tu veux des services distincts (ex: worker d’évaluation séparé du worker vocal).

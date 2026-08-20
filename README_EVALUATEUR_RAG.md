# 🧠 Agent 4 — Évaluateur RAG Few-Shot : Logique Technique Complète

> Documentation dédiée au **dernier agent** du pipeline SmartRecrut : l'évaluateur
> qui transforme la transcription d'un entretien vocal en rapport RH noté sur 6
> critères.
>
> Fichiers concernés :
> - `app/agents/evaluation_agent.py` — orchestration de l'évaluation
> - `app/services/eval_rag_service.py` — service RAG (indexation + recherche)
> - `app/application/evaluation/runner.py` — point d'entrée public (backward-compatible)
> - `data/benchmarks/eval_benchmarks.json` — cas étalonnés (Few-Shot)

---

## 1. Vue d'ensemble

L'agent reçoit **la transcription texte** d'un entretien LiveKit (Professeur Penpen ↔
candidat) et produit :

1. **6 scores** sur 10 : pertinence, clarté, cohérence, maîtrise technique,
   soft skills, argumentation.
2. Un **commentaire + forces + faiblesses** par question.
3. Une **synthèse globale** et une **recommandation** (`A recruter` / `Revoir` / `Rejeter`).
4. Un **rapport complet persisté dans MongoDB** (sous-document `candidats.evaluations`).

L'idée centrale est le **Few-Shot prompting avec retrieval augmenté (RAG)** :
au lieu de demander au LLM de noter "dans le vide", on lui fournit, pour chaque
question, les **cas étalonnés les plus similaires** (question + réponse de référence
+ scores + justification) et on lui demande de noter **par comparaison**.

```
Transcription LiveKit (texte brut)
        │
        ▼
┌─────────────────────────────────────────────────────────────┐
│ 1. INDEXATION (idempotente, versionnée)                     │
│    eval_benchmarks.json → ChromaDB (eval_benchmarks)        │
└─────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────┐
│ 2. EXTRACTION Q/R                                           │
│    "AGENT: … / CANDIDAT: …" → [{question, reponse}, …]      │
└─────────────────────────────────────────────────────────────┘
        │   boucle sur chaque paire
        ▼
┌─────────────────────────────────────────────────────────────┐
│ 3. RETRIEVAL (RAG — PAS de LLM ici)                         │
│    embedding question+réponse (all-MiniLM-L6-v2)            │
│    → top-K cas étalonnés dans ChromaDB                      │
│    → filtre par seuil de similarité (0.80 par défaut)       │
└─────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────┐
│ 4. GÉNÉRATION (LLM : Gemini 3.6 Flash)                │
│    SYSTEM_PROMPT (barème 6 critères)                        │
│    + [QUESTION] + [RÉPONSE] + [bloc Few-Shot : cas étalonnés]│
│    → JSON {6 scores, commentaire, forces, faiblesses}       │
└─────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────┐
│ 5. AGRÉGATION                                               │
│    moyennes des 6 critères sur toutes les questions         │
└─────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────┐
│ 6. SYNTHÈSE GLOBALE (2e appel LLM)                          │
│    synthèse + forces/faiblesses + recommandation            │
└─────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────┐
│ 7. PERSISTANCE MongoDB                                      │
│    $push dans candidats.evaluations + $set scores/statuts   │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. Réponse clé : où le LLM intervient-il dans le RAG ?

Le mot "RAG" recouvre deux briques distinctes :

| Brique | Technologie | LLM ? |
|---|---|---|
| **Retrieval** (recherche des cas) | `sentence-transformers/all-MiniLM-L6-v2` + ChromaDB | ❌ Non — modèle d'embeddings (384 dims) |
| **Génération** (évaluation) | Gemini **`gemini-3.6-flash`** | ✅ Oui |

> ⚠️ **Le retrieval n'utilise aucun LLM.** La similarité est calculée dans
> l'espace vectoriel (cosinus) entre l'embedding de la question et les embeddings
> des cas étalonnés. Le LLM n'intervient **qu'au moment de la génération** :
> il reçoit les cas retrouvés et produit la notation.

Le LLM exact est défini dans `app/infrastructure/providers/gemini_llm.py` :

```python
GEMINI_EVAL_MODEL = os.getenv("GEMINI_EVAL_MODEL", "gemini-3.6-flash")

def build_evaluation_llm() -> GeminiLLM:
    return GeminiLLM(model=GEMINI_EVAL_MODEL, temperature=0.2)
```

C'est le SDK officiel **`google-genai`** (`AsyncClient`) avec le modèle
**`gemini-3.6-flash`**. Il faut `GOOGLE_API_KEY` dans l'environnement.
Le modèle est configurable via `GEMINI_EVAL_MODEL`, la température via
`GEMINI_EVAL_TEMPERATURE` (défaut 0.2).

> Note : l'agent vocal (Professeur Penpen) utilise **Groq `llama-3.3-70b-versatile`**
> avec fallback `gpt-4o-mini` (voir `entrypoints/worker.py`). L'évaluateur, lui,
> **n'utilise que Gemini 3.6 Flash** — c'est un chemin LLM distinct, sans
> OPENAI_API_KEY.

---

## 3. Étape 1 — Indexation des cas étalonnés (ChromaDB)

Fichier : `app/services/eval_rag_service.py`

### Source des données

- Fichier : `data/benchmarks/eval_benchmarks.json`
- Collection ChromaDB : **`eval_benchmarks`**
- Chaque cas contient : `id`, `question`, `reponse_candidat` (ou `reference_answer`),
  `scores.{pertinence, clarte, coherence, maitrise_technique, soft_skills,
  capacite_argumentation}`, `justification`.

### Mécanique d'indexation (`index_benchmarks_in_chromadb`)

1. **Hash SHA-256** du contenu JSON (`_compute_benchmark_hash`) — clé
   `benchmark_source_hash` stockée dans les métadonnées de la collection.
2. Si la collection contient déjà des données **et** que le hash diffère
   (fichier modifié ou collection héritée non versionnée) → **purge totale**
   (`collection.delete(where={})`) puis ré-indexation. Évite une base corrompue.
3. Si le hash est identique → **skip** (idempotence, pas de re-index).
4. Pour chaque cas : le texte vectorisé est **`question + "\n" + reference_answer`**
   (concaténation — pas la question seule), normalisé (norme 1).
5. Métadonnées stockées : `question`, `reference_answer`, les 6 scores, `justification`.

### Pourquoi `question + réponse` ?

L'index est construit sur ce format **et la requête aussi** (question + réponse du
candidat). Cela **lève l'asymétrie index/requête** : la recherche compare des objets
comparables, ce qui améliore nettement la pertinence du retrieval.

### Préchargement

`ensure_benchmarks_indexed()` est appelé :
- au démarrage (prewarm)
- au début de `evaluate_interview()` (garde : si l'indexation échoue, l'évaluation
  continue **sans** contexte Few-Shot — le système ne bloque jamais).

### Singleton du modèle d'embeddings

```python
_MODEL = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
```

Il réutilise le singleton préchargé par `app/config/context.py`
(`preload_embeddings_model`) pour éviter une double instance en mémoire.

---

## 4. Étape 2 — Extraction des paires Question/Réponse

Fichier : `app/services/eval_rag_service.py` → `extract_qa_pairs(transcript)`

### Parse des marqueurs

La transcription doit contenir des étiquettes de locuteur. Patterns reconnus
(insensibles à la casse) :

| Locuteur | Patterns |
|---|---|
| **Agent** | `AGENT:`, `Professeur Penpen:`, `Recruteur:`, `Assistant:`, `[AGENT]` |
| **Candidat** | `CANDIDAT:`, `Interlocuteur:`, `Candidat:`, `Vous:`, `User:`, `[CANDIDAT]`, `USER:` |

### Règles de regroupement

1. Les lignes consécutives d'un **même locuteur** (séparées par une ligne vide)
   sont **fusionnées** en un seul tour de parole.
2. Chaque tour `agent` est apparié avec le **premier tour `candidat` suivant** →
   paire `{question, reponse}`.
3. **Fallback 1** — aucun marqueur détecté : alternance ligne à ligne
   (`agent`, `candidat`, `agent`, …) selon l'index pair/impair.
4. **Fallback 2** — aucune paire construite : tout le texte des candidats et tout
   le texte de l'agent sont agrégés en une seule paire géante.

### Exemple

```
AGENT: Bonjour, pouvez-vous vous présenter ?
CANDIDAT: Je suis Data Scientist...
CANDIDAT: J'ai 5 ans d'expérience...

AGENT: Parlez-moi de votre dernier projet.
CANDIDAT: J'ai travaillé sur un pipeline NLP...
```

→ 2 paires Q/R (les deux tours CANDIDAT consécutifs sont fusionnés).

---

## 5. Étape 3 — Retrieval : recherche sémantique (le "R" du RAG)

Fichier : `app/services/eval_rag_service.py`

### Pipeline de requête (`build_rag_context_for_question`)

1. **Construction du texte de requête** : `question + "\n" + answer_candidat`
   (si la réponse est fournie) — même format que l'index.
2. **Embedding** de la requête avec `all-MiniLM-L6-v2`, `normalize_embeddings=True`.
3. `collection.query(query_embeddings=[...], n_results=min(TOP_K, count),
   include=["metadatas", "documents", "distances"])`.
4. **Conversion distance → similarité** :

   Pour des vecteurs unitaires (normalisés) : `||u − v||² = 2 − 2·cos(u, v)`
   donc **`cos(u, v) = 1 − d²/2`** (formule exacte, pas une approximation).

5. **Filtrage par seuil** (`RAG_SIMILARITY_THRESHOLD`, défaut **0.80**) :
   seuls les cas avec `similarity >= 0.80` sont injectés dans le prompt.
   - Si aucun cas ne passe le seuil → contexte vide → le LLM évalue sur ses
     connaissances générales (**graceful degradation**, pas d'erreur).
   - Seuil ≤ 0 → désactivation du filtre.
6. **Tri** par similarité décroissante.

### Paramètres configurables (env)

| Variable | Défaut | Rôle |
|---|---|---|
| `RAG_TOP_K` | `3` | Nombre de cas similaires retournés par question |
| `RAG_SIMILARITY_THRESHOLD` | `0.80` | Seuil minimum de similarité pour injecter un cas |

### Robustesse

- La recherche est encapsulée dans un `try/except` : tout échec ChromaDB retourne
  `[]` (jamais de crash de l'évaluation).
- Les métadonnées sont lues via helpers sécurisés (`_safe_str`, `_safe_float`).
- Fallback sur le document stocké si `reference_answer` manque en métadonnées.

---

## 6. Étape 4 — Génération LLM : le prompt Few-Shot

Fichier : `app/agents/evaluation_agent.py`

### Prompt système (`SYSTEM_PROMPT`)

Il définit :
- **l'identité** : évaluateur expert objectif ;
- **la méthode** : comparer la réponse aux cas étalonnés fournis (ou évaluer sur
  connaissances générales si aucun cas) ;
- **le barème des 6 critères** (chacun détaillé avec ce qu'il mesure) ;
- **le format de sortie strict JSON** (6 scores + commentaire + forces + faiblesses) ;
- **les règles de notation** : "si la réponse est MEILLEURE que la référence, note
  au-dessus ; si INFÉRIEURE, note en dessous" ; forces/faiblesses spécifiques et
  concrètes ; ne renvoyer que le JSON.

### Prompt utilisateur (`_build_evaluation_prompt`)

```
=== QUESTION POSÉE ===
<question du candidat>

=== RÉPONSE DU CANDIDAT ===
<réponse du candidat>

Voici les cas étalonnés les plus proches de cette question :

--- CAS ÉTALONNÉ : bench-XXX ---
Question : <question référence>
Réponse de référence : <réponse référence>
Scores attribués :
  - Pertinence : X/10
  - Clarté : X/10
  - Cohérence : X/10
  - Maîtrise Technique : X/10
  - Soft Skills : X/10
  - Argumentation : X/10
Justification : <justification expert>
--- FIN DU CAS ÉTALONNÉ ---

Consigne : Évalue la réponse du candidat en te basant sur ces références.
Compare la qualité, la pertinence et la structure de sa réponse aux cas étalonnés ci-dessus.
Les scores doivent être cohérents avec les écarts observés par rapport aux références.

Évalue maintenant la réponse du candidat selon les critères définis.
Retourne UNIQUEMENT le JSON.
```

### Appel LLM (`_evaluate_single_qa`)

1. `llm = build_evaluation_llm()` → Gemini **`gemini-3.6-flash`**
   (SDK `google-genai`, voir `app/infrastructure/providers/gemini_llm.py`).
2. `await llm.generate(system_prompt=SYSTEM_PROMPT, user_prompt=prompt)` →
   un seul appel, sortie JSON forcée via `response_mime_type="application/json"`.
3. **Extraction JSON robuste** (`_extract_json_object`) : premier `{` → dernier `}`,
   puis `json.loads`.
4. **Bornage des scores** `max(0.0, min(10.0, x))`.
5. Champs absents ou non numériques → `None` → la question est marquée
   **non évaluée** et **exclue des moyennes** (pas de score à 0 injuste).

### Gestion d'erreur

En cas d'échec LLM (timeout, JSON invalide…) :
- `evaluation_error` est rempli (tronqué à 200 caractères) ;
- les scores restent `None` ;
- le commentaire indique l'erreur ;
- **l'évaluation continue** pour les autres questions ; le rapport est tout de
  même persisté avec les questions valides.

---

## 7. Étape 5 — Agrégation : moyennes globales

`EvaluationReport.compute_averages()`

- Seules les questions avec **les 6 scores non-None** (`is_evaluated()`) comptent.
- Chaque critère est moyenné **sur le nombre de valeurs disponibles** (les `None`
  sont ignorés).
- `moyenne_generale` = moyenne arithmétique des 6 moyennes de critères.

---

## 8. Étape 6 — Synthèse globale (2ᵉ appel LLM)

`_generate_synthese(evaluations)`

- Construit un **résumé condensé** des évaluations : pour chaque question →
  extrait de la question, moyenne, 2 forces, 2 faiblesses, commentaire tronqué ;
  puis moyennes globales par critère.
- `SYNTHESE_PROMPT` demande un JSON : `synthese_globale` (3-5 phrases),
  `forces_globales`, `faiblesses_globales`, `recommandation`
  (`A recruter` | `Revoir` | `Rejeter`), `recommandation_justification`.
- **Même modèle** : `gemini-3.6-flash`.
- Échec → **valeurs par défaut** (`"En attente"`, synthèse automatique).

---

## 9. Étape 7 — Persistance MongoDB

`evaluate_interview()` → `report.to_persist_dict(transcript)`

### Résolution du candidat (`resolve_candidat_doc`)

L'identifiant reçu (`participant_identity`) peut être :
1. un **ObjectId complet** (`ObjectId.is_valid`) ;
2. un **préfixe ObjectId de 12 hex** (le `room_name` LiveKit tronque l'id à 12
   caractères : `recrut-XXXX-interview`) → requête `$expr + $regexMatch` sur `$_id`;
3. un **uuid** ChromaDB ;
4. un **email**.

### Écriture

- **Candidat trouvé** :
  `$push` du rapport dans `candidats.evaluations` + `$set` :
  - `decision_status: "EVALUATED"`
  - `evaluation_status: "done"`
  - `evaluation_scores: {6 scores arrondis à 2}`
  - `decision: recommandation`
- **Candidat introuvable** : `update_one(..., upsert=True)` via l'email → le candidat
  est **créé à la volée** avec le rapport.

### Rapport persisté (structure)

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
      "scores": {"score_pertinence": …, 6 critères},
      "commentaire": "...",
      "forces": [...],
      "faiblesses": [...]
    }
  ]
}
```

---

## 10. Points d'entrée & garde anti-double

### Quatre chemins convergent vers `runner.evaluate_interaction_async`

| Déclencheur | Fichier |
|---|---|
| `POST /interview/end` (raccrochage candidat) | `app/api/main.py` → `_trigger_evaluation_if_needed` |
| Worker `_shutdown_agent()` (room.disconnected) | `entrypoints/worker.py` → `_notify_evaluate_background()` (HTTP fire-and-forget) |
| `POST /orchestrator/evaluate-background` | `app/api/main.py` → garde anti-double + `asyncio.create_task` |
| `POST /orchestrator/evaluate-transcript` | `app/api/main.py` |

> **Correctif rapidité — découplage du cycle de vie LiveKit** : le shutdown du
> worker n'exécute plus l'évaluation lourde dans son propre event loop (tuée au
> teardown du job). Il notifie l'API Orchestrator via `_notify_evaluate_background()`
> (POST `{candidat_id, transcription}`, thread daemon, timeout 10 s) ; l'API
> répond immédiatement et lance `evaluate_interaction_async` en tâche de fond.
> `ORCHESTRATOR_URL` (défaut `http://localhost:8081` ; `http://orchestrator-api:8081`
> dans Docker-compose).

> **Correctif rapidité — évaluation LLM parallélisée** : dans `evaluate_interview()`,
> les paires Q/R sont évaluées **en parallèle** avec un sémaphore `EVAL_CONCURRENCY`
> (défaut `3`, configurable en env) au lieu d'être séquentielles. L'ordre des
> résultats est préservé (`asyncio.gather`) et le temps total est réduit d'un
> facteur ~3.

### Garde anti-double (`evaluation_status`)

| Valeur | Signification | Déclenchement refusé si |
|---|---|---|
| *(absent)* | jamais lancée | — |
| `in_progress` | évaluation en cours | ✅ |
| `done` | rapport persisté | ✅ |

Le statut est aussi vérifié sur `decision_status == "EVALUATED"`. Résultat :
**l'évaluation n'est jamais exécutée deux fois**, quel que soit l'ordre d'arrivée
des déclencheurs (c'est important : `/interview/end` et le shutdown worker
arrivent en parallèle).

### Mode background

`evaluate_interaction_background(..., background_tasks=None)` :
- avec `background_tasks` FastAPI → `add_task(...)` ;
- sinon → `asyncio.create_task(...)`.

Ne bloque jamais le flux vocal.

---

## 11. Comportements dégradés (résilience)

| Scénario | Comportement |
|---|---|
| `eval_benchmarks.json` absent/invalide | Évaluation sans Few-Shot (connaissances générales) |
| Indexation ChromaDB en échec | Idem, warning loggé, pas de crash |
| Aucun cas ≥ seuil 0.80 | Contexte Few-Shot vide → évaluation sans référence |
| Recherche ChromaDB en échec | Retour `[]`, évaluation sans référence |
| LLM en échec sur une question | Question non notée, **exclue des moyennes**, `evaluation_error` loggée |
| LLM en échec pour la synthèse | Valeurs par défaut (`En attente`) |
| Transcription vide / sans paires Q/R | `return None` (aucun rapport créé) |
| Candidat introuvable en base | Upsert par email → candidat créé à la volée |
| Collection de benchmarks obsolète | Hash SHA-256 détecte le changement → purge + ré-index |

---

## 12. Configuration rapide

```bash
# Nécessaire
GOOGLE_API_KEY=AIza...           # LLM Gemini 3.6 Flash (évaluation)

# Optionnel
GEMINI_EVAL_MODEL=gemini-3.6-flash        # modèle d'évaluation
GEMINI_EVAL_TEMPERATURE=0.2                # température de génération
RAG_TOP_K=3                      # cas similaires par question
RAG_SIMILARITY_THRESHOLD=0.80    # seuil de similarité cosinus
EVAL_CONCURRENCY=3               # appels LLM simultanés pendant l'évaluation (défaut 3)
ORCHESTRATOR_URL=http://localhost:8081  # API Orchestrator (worker → évaluation arrière-plan)
CHROMA_PERSIST_DIR=./chroma_db   # si ChromaDB local
# ou CHROMA_HOST / CHROMA_API_KEY / CHROMA_TENANT / CHROMA_DATABASE (cloud)
```

---

## 13. Schéma relationnel des données

```
data/benchmarks/eval_benchmarks.json
        │  ensure_benchmarks_indexed()  (auto, versionné par hash)
        ▼
ChromaDB — collection "eval_benchmarks"
        │  build_rag_context_for_question(question, top_k=3, answer)
        ▼
        │  top-K cas ≥ 0.80 → bloc Few-Shot
        ▼
LLM Gemini 3.6 Flash (gemini-3.6-flash)
        │  6 scores + commentaire + forces + faiblesses (JSON)
        ▼
MongoDB — candidats.evaluations[] (rapport complet)
        │
        ▼
GET /reports/download/{candidat_id} → rapport RH (frontend)

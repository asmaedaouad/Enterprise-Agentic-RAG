# AtlasTech Enterprise Agentic RAG

Assistant interne qui répond aux questions des employés d'**AtlasTech** à partir de leurs documents (PDF et Excel), avec des réponses citées et tracées.

Tout fonctionne **en local** : Ollama, Chroma et PostgreSQL. Aucun document ne part vers un service externe.

---

## Sommaire

1. [Démarrage rapide](#1-démarrage-rapide)
2. [Architecture et flux](#2-architecture-et-flux)
3. [Fonctionnalités par phase](#3-fonctionnalités-par-phase)
4. [Utilisation de l'application](#4-utilisation-de-lapplication)
5. [API HTTP](#5-api-http)
6. [Détail des phases](#6-détail-des-phases)
7. [Évaluation](#7-évaluation)
8. [Tests et qualité](#8-tests-et-qualité)
9. [Limites connues et travail restant](#9-limites-connues-et-travail-restant)
10. [Structure du projet](#10-structure-du-projet)
11. [Configuration](#11-configuration)

---

## 1. Démarrage rapide

### Prérequis

- **Miniconda** (ou Anaconda) — <https://docs.anaconda.com/miniconda/install/>
- **Docker Desktop** — pour PostgreSQL
- **Ollama** — <https://ollama.com>

Sous Windows, utiliser **Miniconda Prompt** si `conda` n'est pas reconnu dans PowerShell.

### Installation

```bash
conda create -n atlastech python=3.11 -y
conda activate atlastech
python -m pip install -r requirements.txt
ollama pull bge-m3       # embeddings, environ 1,2 Go
ollama pull mistral:7b   # génération, environ 4,4 Go
cp .env.example .env     # optionnel — Windows : copy .env.example .env
```

Le fichier `.env` est ignoré par Git. Sans `.env`, les valeurs par défaut de `src/config.py` correspondent à `docker-compose.yml`.

### Lancer l'application

```bash
docker compose up -d                              # PostgreSQL sur le port 5433
ollama serve                                      # ou ouvrir l'application Ollama
python -m uvicorn src.main:app --reload           # API sur http://127.0.0.1:8000
```

Puis créer une clé utilisateur et ouvrir l'interface web :

```bash
python -m scripts.manage_users create alice --role admin
# La clé atk_... s'affiche une seule fois.
# Ouvrir http://127.0.0.1:8000/ et saisir la clé.
```

### Indexer les documents d'exemple

Le corpus de démonstration contient 9 PDF (`data/documents/`) et 3 classeurs Excel (`data/structured_data/`).

```bash
python -m scripts.import_existing --index
```

Les PDF sont importés et indexés automatiquement. Les fichiers Excel ne passent pas par `import_existing` : les envoyer avec `POST /documents/upload`.

Vérifier l'état des documents :

```bash
curl -H "X-API-Key: VOTRE_CLE" http://127.0.0.1:8000/documents?status=indexed
python -m scripts.reconcile_index
```

---

## 2. Architecture et flux

```text
PARTIE OFFLINE (une fois par document)
  document -> validation -> PostgreSQL + fichier
           -> extraction -> nettoyage -> découpage
           -> embeddings (bge-m3) -> index Chroma

PARTIE ONLINE (à chaque question)
  question -> vérification (étape 0)
           -> agent déterministe
                -> outil Excel exact (si nécessaire)
                -> recherche hybride des passages (si nécessaire)
           -> faits vérifiés + passages numérotés
           -> modèle local mistral:7b (étape 2)
           -> vérification des citations et du grounding (Phase 5B)
           -> réponse + sources + avertissements
```

| Élément | Technologie | Rôle |
|---|---|---|
| Base relationnelle | PostgreSQL 16 (port 5433) | Documents, utilisateurs et clés API, conversations, messages |
| Index vectoriel | Chroma (`storage/chroma/`) | Vecteurs et métadonnées des segments |
| Embeddings | Ollama + `bge-m3` (1024 dimensions) | Vectorisation multilingue des documents et des questions |
| Génération | Ollama + `mistral:7b`, température 0 | Rédaction de la réponse à partir des faits et passages |
| Outil structuré | pandas / openpyxl, sans LLM | Calculs exacts et recherches dans les classeurs Excel |
| Interface | FastAPI + HTML/CSS/JS sans build | API et interface web |

---

## 3. Fonctionnalités par phase

| Phase | Fonctionnalité | Code | État |
|---|---|---|---|
| Phase 1 | Réception, validation, classification et stockage des documents | `src/document_management/` | Fait |
| Phase 2 | Extraction PDF/Excel, nettoyage, découpage, embeddings, index Chroma | `src/ingestion/` | Fait |
| Phase 3 | Upload automatiquement indexé + outil Excel déterministe | `src/ingestion/pipeline.py`, `src/tools/` | Fait |
| Online 0-2 | Vérification de la question, retrieval hybride, génération citée | `src/retrieval/`, `src/generation/` | Fait |
| Phase 4 | Agent déterministe : outil Excel, retrieval ou les deux | `src/agent/` | Fait |
| Phase 5A | Authentification par clé API et ACL par catégorie | `src/auth/`, `src/main.py` | Fait |
| Phase 5B | Vérification déterministe des citations, nombres et entités | `src/generation/verification.py` | Fait |
| Frontend | Chat, conversations multiples, suivi, citations, authentification | `frontend/`, `src/conversations/` | Fait |
| Évaluation essentielle | Recall@5, MRR@5, RAGAS, citations, abstention, temps | `scripts/eval_essential.py` | Préparé, pas exécuté |

---

## 4. Utilisation de l'application

### Interface web

L'interface est servie par la même API FastAPI : `GET /` redirige vers `/app/`. Les fichiers de `frontend/` sont en HTML, CSS et JavaScript sans dépendance externe.

| Fonction | Comportement |
|---|---|
| Connexion | Saisie de la clé API, vérifiée par `GET /auth/me`. La clé est gardée dans `sessionStorage`, ou `localStorage` si « Mémoriser » est coché. |
| Conversations | Création, sélection, renommage et suppression dans la barre latérale. Chaque utilisateur ne voit que ses conversations. |
| Questions de suivi | L'historique récent est transmis à l'agent. Le contexte est marqué **NON preuve** : seuls les passages et faits retrouvés pour la question courante produisent les citations. |
| Citations | Chaque numéro `[n]` est cliquable et met en évidence la carte source correspondante (citation, type, extrait, lignes Excel). |
| Catégories | Le sélecteur ne propose que les catégories autorisées pour le rôle. Une catégorie interdite renvoie `403`. |
| Erreurs | En cas d'erreur `403`, `422` ou `5xx`, la question revient dans le champ avec le message et la référence de requête. Aucun message n'est enregistré. |

Limites de l'interface : pas de streaming (la réponse arrive à la fin), pas de rendu Markdown, interface en français uniquement, pas encore d'écran d'upload ou de gestion des documents.

### Gestion des utilisateurs et des clés

```bash
python -m scripts.manage_users create alice --role hr
python -m scripts.manage_users create bob --role finance --categories Finance,Projects,General
python -m scripts.manage_users list
python -m scripts.manage_users disable alice   # enable / rotate / delete
```

| Rôle | Catégories autorisées par défaut |
|---|---|
| `admin` | HR, IT, Finance, Projects, General |
| `hr` | HR, General |
| `finance` | Finance, Projects, General |
| `it` | IT, General |
| `employee` | General |

La liste réellement appliquée est stockée par utilisateur dans `allowed_categories`. Une clé est affichée une seule fois ; seule son empreinte PBKDF2 est stockée.

---

## 5. API HTTP

Toutes les routes exigent l'en-tête `X-API-Key` (sauf `/` et `/app/`). Les erreurs utilisent le format `{"detail": {"code": "...", "message": "...", "request_id": "..."}}` avec l'en-tête `X-Request-ID`.

### Documents

| Action | Requête |
|---|---|
| Envoyer un document | `POST /documents/upload` — form-data, clé `file` |
| Lister | `GET /documents` — filtres `?category=HR`, `?status=indexed` |
| Voir un document | `GET /documents/{document_id}` |
| Corriger la classification | `PATCH /documents/{document_id}` — ex. `{"category": "Finance", "version": "2.0"}` |
| Réindexer | `POST /documents/{document_id}/index` |
| Supprimer | `DELETE /documents/{document_id}` |

Codes d'upload : `201` ajouté, `400` fichier vide, `409` doublon, `413` trop gros, `415` format refusé, `422` fichier corrompu.

Formats acceptés à l'upload : PDF, DOCX, TXT, XLSX, CSV (20 Mo maximum). Seuls **PDF et XLSX** sont indexés ; les autres formats sont stockés avec `status = failed` et un message clair.

### Question / réponse

```http
POST /ask
Content-Type: application/json
X-API-Key: VOTRE_CLE

{"question": "Combien de jours de congés ai-je par an ?", "k": 8, "mode": "hybrid", "category": null, "debug": false}
```

| Champ | Défaut | Rôle |
|---|---|---|
| `question` | requis | Question validée (nettoyage, vide, longueur, contenu, question trop vague) |
| `k` | `8` | Nombre de passages, borné de `1` à `20` |
| `mode` | `hybrid` | `dense` ou `hybrid` |
| `category` | `null` | Filtre optionnel : `HR`, `IT`, `Finance`, `Projects` ou `General` |
| `debug` | `false` | Ajoute `debug.plan`, `debug.tool_results`, `debug.raw` et `debug.passages` |

La réponse contient `answer`, `refused`, `sources`, `warnings`, `verification`, `tools_used`, `model`, `seconds`, `prompt_tokens`, `output_tokens` et `request_id`. Les erreurs sont documentées dans le tableau ci-dessous.

| Cas | Statut | Code |
|---|---|---|
| Clé absente ou invalide | `401` | `missing_api_key`, `invalid_api_key` |
| Catégorie interdite au rôle | `403` | `forbidden_category` |
| Question refusée | `422` | `empty`, `too_short`, `too_long`, `no_content`, `too_vague` |
| Requête invalide | `422` | `validation_error` |
| Délai embeddings / LLM dépassé | `504` | `embedding_timeout`, `llm_timeout` |
| Erreur embeddings / LLM / index | `503` | `embedding_error`, `llm_error`, `index_mismatch` |
| Auth indisponible | `503` | `auth_unavailable` |
| Erreur inattendue | `500` | `internal_error` |

### Conversations

| Action | Requête |
|---|---|
| Lister ses conversations | `GET /conversations` |
| Créer une conversation | `POST /conversations` |
| Lire une conversation | `GET /conversations/{id}` |
| Renommer | `PATCH /conversations/{id}` — `{"title": "..."}` |
| Supprimer | `DELETE /conversations/{id}` |
| Envoyer un message | `POST /conversations/{id}/messages` — `{"question": "..."}` |

La conversation d'un autre utilisateur renvoie `404`.

---

## 6. Détail des phases

### Partie offline

#### Phase 1 — Gestion documentaire

Chaque fichier envoyé passe par 9 étapes dans `src/document_management/upload.py` :

1. Upload par `POST /documents/upload`.
2. Validation : format, taille maximale (20 Mo), fichier non vide et lisible.
3. Doublon : refus `409` si le SHA-256 existe déjà.
4. Identifiant : UUID généré automatiquement.
5. Métadonnées : titre, version, date, type.
6. Classification : préfixe du nom (`HR_`, `IT_`, `FIN_`, `PROJ_`, `GEN_`), sinon mots-clés du contenu, sinon `General`. Correction possible par `PATCH`.
7. Stockage : fichier original dans `storage/documents/originals/<uuid>.<ext>`.
8. PostgreSQL : métadonnées dans la table `documents`, `status = stored`.
9. Document prêt pour l'indexation.

Le stockage par UUID évite tout mélange entre deux fichiers du même nom. Les originaux ne sont jamais modifiés.

#### Phase 2 — Préparation et index

| Étape | Traitement | Fichier |
|---|---|---|
| Extraction PDF | Texte page par page, titres repérés par police grasse et taille | `extraction.py` |
| Extraction Excel | Une feuille = une page ; une ligne = une phrase autonome avec noms de colonnes | `extraction_excel.py` |
| Nettoyage | En-têtes et pieds de page répétés retirés, caractères parasites remplacés | `cleaning.py` |
| Découpage | PDF : segments d'environ 400 tokens (500 max), 15 % de chevauchement, coupés aux sections. Excel : 250 tokens, sans chevauchement | `chunking.py` |
| Embeddings | `bge-m3` via Ollama, vecteurs normalisés de 1024 dimensions | `embeddings.py` |
| Index Chroma | `upsert`, similarité cosinus, filtres `category` et `document_id`, contrôle du modèle d'embeddings | `indexing.py` |

Chaque segment conserve : document, titre, section, pages, catégorie, type de source, `citation` et `embedding_text`.

Changer de modèle d'embeddings impose de supprimer l'index (`storage/chroma/`) et de tout réindexer : l'index refuse de mélanger deux modèles (`IndexMismatchError`).

#### Phase 3 — Upload indexé et indexation sûre

- Un upload PDF/XLSX déclenche une tâche de fond : `processing` -> `indexed` (avec `chunk_count`) ou `failed` (avec `index_error`).
- `POST /documents/{id}/index` réindexe un document, sans doublon.
- `PATCH` de catégorie met à jour Chroma sans recalculer les vecteurs ; `PATCH` de titre réindexe.
- `DELETE` retire Chroma, PostgreSQL et le fichier. Si Chroma échoue, rien n'est supprimé.
- **Réindexation sûre** : les nouveaux vecteurs sont calculés avant toute écriture, avec des identifiants propres à la tentative. Les anciens segments restent en place jusqu'à la mise à jour PostgreSQL, puis sont supprimés. Un échec nettoie seulement les nouveaux segments.
- Un verrou par document (`RLock`) sérialise les opérations dans un même processus API. Il n'est pas partagé entre plusieurs workers.
- `python -m scripts.reconcile_index` compare PostgreSQL et Chroma en lecture seule (code de sortie 0 si cohérent, 1 sinon).

Réglage : `AUTO_INDEX=false` dans `.env` désactive l'indexation automatique.

### Partie online

#### Étape 0 — Vérification de la question

La question est contrôlée avant tout appel d'embeddings (`src/retrieval/query.py`) :

| Contrôle | Exemple refusé | Code |
|---|---|---|
| Vide après nettoyage | `""`, `"   "` | `empty` |
| Moins de 3 caractères | `"ab"` | `too_short` |
| Plus de 1000 caractères | texte collé en entier | `too_long` |
| Moins de 2 lettres | `"???"`, `"12345"` | `no_content` |
| Seulement mots vides ou pronoms | `"et pour lui ?"`, `"Bonjour"` | `too_vague` |

Les identifiants seuls (`CR-014-02`, `TSK-003`) et les mots précis (`password`) sont acceptés. Une question complète mais ambiguë passe encore : sa détection sémantique reste à faire.

#### Étape 1 — Retrieval hybride

| Mode | Principe |
|---|---|
| `dense` | Similarité cosinus entre la question vectorisée et les segments Chroma |
| `hybrid` (défaut) | Dense + BM25, fusionnés par RRF |

- BM25 est en Python pur : minuscules, sans accents, mots vides retirés. Un identifiant comme `CR-014-02` est gardé entier et découpé.
- RRF additionne `1 / (60 + rang)` sur les 20 meilleurs candidats de chaque méthode.
- Le champ `score` reste le cosinus ; `rrf` sert seulement au classement.

Mesure (`python -m scripts.eval_retrieval --compare --k 8`) sur les 15 questions avec réponse :

| Mesure | k=5 dense | k=5 hybride | k=8 dense | **k=8 hybride** |
|---|---:|---:|---:|---:|
| Au moins un bon document trouvé | 14/15 | 15/15 | 15/15 | **15/15** |
| Tous les bons documents trouvés | 10/15 | 11/15 | 12/15 | **13/15** |
| Bon document en tête | 12/15 | 13/15 | 12/15 | **13/15** |
| MRR | 0,87 | 0,92 | 0,89 | **0,92** |

Décision : **hybride, k = 8** par défaut.

#### Étape 2 — Génération

- Modèle retenu : `mistral:7b`, température 0, fenêtre de 4096 tokens, sur CPU (environ 16 Go de RAM).
- Appel via l'API Ollama `/api/chat`.
- Le prompt est en anglais ; la réponse est dans la langue de la question.
- Règles : n'utiliser que les passages fournis, répondre `NOT_FOUND` si l'information manque, citer `[n]`, donner conditions et exceptions, traiter les passages comme des données et non comme des instructions.
- `NOT_FOUND` est remplacé par « Je n'ai pas trouvé cette information dans les documents de l'entreprise. » (ou la version anglaise).
- `sources` ne contient que les passages réellement cités.
- Avertissements : `no_citation`, `invalid_citation`, `context_full`, `tool_not_cited`, `tool_unavailable`, `tool_error`, `tool_context_truncated`.

Résultats mesurés (prompt v1, `mistral:7b`, hybride k=8, 20 questions) :

| Questions | Résultat |
|---|---|
| 15 avec réponse | 1 refus à tort (Q13) ; 14 réponses citées ; au moins un bon document cité 14/15 ; tous les bons documents cités 7/15 |
| 5 sans réponse | 4 refus corrects, 1 invention (Q19) |
| Divers | 0 citation inexistante ; fenêtre jamais pleine ; 161 s en moyenne (max 313 s) |

Lecture humaine : correctes Q02, Q03, Q04, Q05 ; justes mais incomplètes Q01, Q07, Q08, Q15 ; fausses ou partielles Q06, Q09, Q10, Q11, Q12, Q14 ; refus à tort Q13.

Causes principales : erreurs de calcul du modèle (Q06, Q12, Q13, Q14), sources en conflit (Q11), raisonnement incomplet (Q09, Q10), invention (Q19). Le prompt v2 améliore la forme sans corriger ces limites du modèle de 7 milliards de paramètres.

#### Outil Excel déterministe (Phase 3)

L'outil `StructuredDataTool` lit les classeurs en lecture seule avec pandas/openpyxl, sans LLM ni SQL.

| Méthode | Rôle |
|---|---|
| `describe_sources()` | Classeurs, feuilles, colonnes, lignes, dates `as_of` |
| `lookup(table, filters, limit)` | Recherche exacte, dates et nombres acceptés |
| `aggregate(table, column, operation, filters)` | `sum`, `mean`, `min`, `max`, `count` |
| `employee_leave(employee)` | Solde de congés et réconciliation |
| `leave_request_facts(employee, request_date, start_date, requested_days)` | Solde restant et jours ouvrés avant le début |
| `projects_overview()` / `project_details(project)` | Écarts de planning et de budget |
| `tasks_report(as_of, project, source_reference, status)` | Tâches en retard, terminées en retard, non terminées |

Chaque résultat contient `tool`, `facts`, `rows`, `sources`, `notes`. Les sources portent le fichier, la feuille, la ligne et une citation (`projects.xlsx, feuille Projects, ligne 2`). Depuis PostgreSQL, elles portent aussi `document_id` et `title`.

Exemples vérifiés sans LLM :

- Q12 : total `561500`, projet le plus dépensier `Client Portal Renewal` (`251000`).
- Q06 : Ravi Patel a `15` jours de solde, `10` après une demande de 5 jours, `5` jours ouvrés entre le 4 et le 14 décembre 2026.
- Q09 : Client Portal Renewal a `42` jours de retard, `11,634 %` de dérive de planning et `6,875 %` de dépassement budgétaire.
- Q13 : tâche en retard `TSK-014` ; terminées en retard `TSK-003`, `TSK-004`, `TSK-020`, `TSK-025`.
- Q11 : actions non terminées `TSK-036`, `TSK-037`, `TSK-038`, `TSK-040`.

Évaluation : `python -m scripts.eval_structured_tools` — **10/10 vérifications réussies**.

#### Agent déterministe et orchestration (Phase 4)

L'agent (`src/agent/planner.py`, `src/agent/orchestrator.py`) est écrit en Python déterministe, sans cadre externe.

```text
question
  -> validate_question()
  -> plan_question(question, tool)
       -> appels outil Excel contrôlés
       -> use_retrieval oui / non
  -> exécution des appels d'outil
  -> retrieve() si nécessaire (ou repli si l'outil échoue)
  -> generate_answer(question, passages, tool_contexts)
  -> réponse citée [1]..[n]
```

- Les passages RAG gardent les numéros `[1]..[k]` ; les blocs d'outil suivent en `[k+1]..`.
- Les blocs d'outil portent `facts`, les notes et la provenance ; le modèle doit recopier les faits sans recalculer.
- En cas d'échec d'outil, l'agent se replie sur le retrieval.
- Ajouts de contrat : `tools_used`, `sources[].tool`, `debug.plan`, `debug.tool_results`.

Évaluation :

- Audit des plans : `python -m scripts.eval_agent --plan-only --set all` — **51/51 plans corrects**.
- Évaluation complète : `python -m scripts.eval_agent --set base --k 8 --mode hybrid`.
- Rapport : `data/evaluation/results/agent_generation_base_mistral-7b_k8_20261222-053641.json`.

| Mesure | Baseline Phase 0/2 | Phase 4 (agent) |
|---|---:|---:|
| Refus à tort sur 15 questions avec réponse | 1/15 | **0/15** |
| Réponse avec au moins une citation | 14/15 | **15/15** |
| Au moins un bon document cité | 14/15 | **15/15** |
| Tous les bons documents cités | 7/15 | **9/15** |
| Chiffres attendus retrouvés (indice) | 29/77 | **33/77** |
| Refus corrects sur 5 questions sans réponse | 4/5 | 4/5 |
| Inventions sur 5 questions sans réponse | 1/5 | 1/5 |
| Numéros de citation inexistants | 0 | 2 |
| Temps moyen / maximum | 161,3 s / 312,6 s | 151,4 s / 311,6 s |

Apports : Q12 et Q13 sont corrigées, Q09 et Q15 sont améliorées, le refus à tort disparaît. Limites restantes : Q06 conclut à tort que le préavis est respecté, Q10 et Q11 restent incomplètes, Q14 garde son erreur de calcul, Q19 invente toujours.

#### Phase 5A — Authentification et ACL

- Chaque requête exige `X-API-Key`. La clé est liée à un utilisateur dont le rôle fixe les catégories autorisées.
- Format de clé : `atk_` + 32 octets aléatoires. Stockage : préfixe public + hachage PBKDF2-HMAC-SHA256 (200 000 itérations, sel de 16 octets), comparaison à temps constant.
- Révocation par `disable` ou `rotate`.
- Contrôles appliqués : `POST /ask` (`403` si catégorie interdite), `GET /documents` (liste filtrée), `GET/PATCH/DELETE/index` (`404` pour un document interdit), upload dans une catégorie interdite (document retiré puis `403`).
- Retrieval : dense et BM25 reçoivent la même liste blanche de catégories.
- Outil Excel : chaque méthode est limitée aux catégories des classeurs qu'elle lit ; un appel hors ACL renvoie `tool_forbidden` et l'agent se replie sur le retrieval filtré.

Audit : `python -m scripts.eval_security` — **17/17 vérifications réussies** (`data/evaluation/results/security_phase5a_20261222-061629.json`).

Limites : rôles et catégories fixes dans le code, pas de rotation automatique ni d'expiration, révocation manuelle.

#### Phase 5B — Vérification des citations et du grounding

`src/generation/verification.py` exécute une vérification déterministe à chaque réponse non refusée :

| Contrôle | Règle | Avertissement |
|---|---|---|
| Citations | Numéros `[n]` existants parmi passages + blocs d'outil | `invalid_citation`, `no_citation`, `tool_not_cited` |
| Nombres | Chaque nombre doit apparaître dans l'union des contextes cités | `unsupported_number` |
| Entités | Identifiants et noms propres doivent apparaître dans les contextes cités | `unsupported_entity` |

Normalisation des nombres : `561,500` = `561 500` = `561500`, `4,3` = `4.3`, arrondis acceptés (`11.6` pour `11.634`). Les marqueurs `[n]` sont retirés avant l'analyse. La vérification est **non bloquante** : elle signale sans modifier la réponse.

Le contexte d'outil est nettoyé avant envoi (`_clean_payload`) : clés privées, valeurs vides et doublons retirés ; chaque bloc est limité à 4000 caractères.

Le champ `verification` contient `checked`, `reason`, `cited`, `numbers_checked`, `unsupported_numbers`, `entities_checked` et `unsupported_entities`.

Audit : `python -m scripts.eval_grounding` — **12/12 vérifications réussies** (`data/evaluation/results/grounding_phase5b_20261222-072038.json`).

Limites : comparaison à l'union des contextes cités (pas citation par citation), entités détectées par règles, avertissements non bloquants.

---

## 7. Évaluation

Les jeux de questions sont dans `data/evaluation/` (voir `data/evaluation/README.md`) :

| Jeu | Fichier | Questions | Contenu |
|---|---|---|---|
| `base` | `questions_answers.json` | 20 (Q01-Q20) | 5 simples, 5 multi-documents, 5 extraction/calcul, 5 sans réponse |
| `extra` | `questions_extra.json` | 31 (X01-X31) | 26 questions de lecture directe, 5 sans réponse |
| `all` | les deux | 51 | |

Commandes principales :

```bash
python -m scripts.eval_retrieval --set all --compare
python -m scripts.eval_structured_tools
python -m scripts.eval_agent --plan-only --set all
python -m scripts.eval_security
python -m scripts.eval_grounding
python -m scripts.eval_agent --set base --k 8 --mode hybrid
python -m scripts.eval_generation --ids Q02,Q16
```

Les rapports sont enregistrés dans `data/evaluation/results/` avec un horodatage. Aucun rapport existant n'est écrasé.

### Évaluation essentielle (préparée, pas encore exécutée)

Le script `scripts/eval_essential.py` est prêt, mais aucun rapport `essential_eval_*.json` n'existe encore. Il mesure :

- **Retrieval** : Recall@5 et MRR@5, mode hybride, k = 5 ;
- **Génération** : Faithfulness et Answer Relevancy avec RAGAS, juge local `mistral:7b`, embeddings `bge-m3` ;
- **Citations** : réponse non refusée, aucune citation invalide, au moins un document source attendu cité ;
- **Abstention** : refus sur les questions sans réponse ;
- **Temps** : temps de réponse moyen.

```bash
python -m scripts.eval_essential              # complet, avec RAGAS
python -m scripts.eval_essential --skip-ragas # sans juge LLM, plus rapide
```

Prérequis : PostgreSQL, Ollama (`mistral:7b`, `bge-m3`) et les 12 documents indexés. Sur CPU, compter plusieurs heures. Le rapport est écrit à la fin dans un nouveau fichier horodaté.

---

## 8. Tests et qualité

```bash
python -m pytest tests -q                 # tous les tests sans Docker ni Ollama (appels simulés)
python -m scripts.quality_gate            # même suite via la porte de qualité locale
```

- `tests/test_db_integration.py` crée une base temporaire `atlastech_test_*` pour PostgreSQL : la base `atlastech` n'est jamais modifiée. Ces tests sont ignorés si PostgreSQL est indisponible.
- Tests dédiés à l'interface et aux conversations : `python -m pytest tests/test_frontend_conversations.py -q`.
- Tests complets de la vérification et de l'agent : `python -m pytest tests/test_verification.py tests/test_agent.py tests/test_generation.py -q`.
- Environnement de référence : Python 3.11, dépendances épinglées dans `requirements.txt`.

Dernière suite complète : **387 tests réussis**.

---

## 9. Limites connues et travail restant

| Sujet | État / limite |
|---|---|
| Calculs et dates | Corrigés pour les questions reconnues par l'agent. Une formulation ou un classeur non prévu retombe sur le retrieval + LLM. |
| Planificateur | Déterministe, couvre les intentions et entités des classeurs actuels. Ne comprend pas les paraphrases très éloignées. |
| Outil Excel | Limité aux trois classeurs et aux opérations en liste blanche ; ne lit pas les règles des PDF ; jours fériés non modélisés. |
| Temps de réponse | 1 à 5 minutes par question sur CPU, surtout à cause de la lecture des passages. |
| Inventions | Q19 reste inventée : un passage voisin est pris pour la réponse. |
| Réponses partielles | Q06, Q10 et Q11 restent incorrectes ou incomplètes malgré des faits exacts. |
| Citations d'outil | Le modèle peut recopier un numéro de ligne Excel comme citation (`invalid_citation`, 2 questions sur 20 en Phase 4). La Phase 5B le signale. |
| Grounding | Vérification conservatrice et non bloquante ; pas de fidélité sémantique complète. |
| Questions ambiguës | Toujours pas détectées sémantiquement. |
| Interface web | Pas de streaming, pas de Markdown, pas d'écran de gestion des documents. |
| Sécurité | Rôles fixes, clés sans expiration, révocation manuelle. |
| Évaluation | Jeu de 20 questions de base (51 au total), justesse humaine ; l'évaluation essentielle avec RAGAS reste à exécuter. |
| Formats | Seuls PDF et XLSX sont indexés ; PDF scannés non pris en charge ; DOCX, TXT et CSV stockés mais non indexés. |

Travail restant :

| # | Étape | État |
|---|---|---|
| 1 | Outils de calcul exacts | Fait (Phase 3) |
| 2 | Agent déterministe outil + retrieval | Fait (Phase 4) |
| 3 | Authentification et ACL | Fait (Phase 5A) |
| 4 | Vérification des citations et du grounding | Fait (Phase 5B) |
| 5 | Interface web chat, conversations, suivi, citations | Fait |
| 6 | Évaluation finale : RAGAS, comparaison `mistral-nemo`, temps | À faire (`eval_essential` prêt, non exécuté) |

---

## 10. Structure du projet

```text
data/
  documents/                 9 PDF d'exemple
  structured_data/           3 classeurs Excel
  evaluation/                jeux de questions et résultats JSON
database/init.sql            tables documents, api_users, conversations, messages
docker-compose.yml           PostgreSQL 16 (port 5433)
frontend/                    interface web (index.html, styles.css, app.js)
scripts/                     import, utilisateurs, évaluations, qualité, réconciliation
src/
  agent/                     planificateur et orchestrateur déterministes (Phase 4)
  auth/                      clés API, rôles, principal, utilisateurs (Phase 5A)
  conversations/             stockage PostgreSQL des conversations et messages
  document_management/       validation, métadonnées, catégorisation, upload, base
  generation/                prompt, client LLM, générateur, vérification (Phase 5B)
  ingestion/                 extraction, nettoyage, découpage, embeddings, index, pipeline
  retrieval/                 validation de question, BM25, hybride, retriever
  tools/                     outil Excel déterministe et dates (Phase 3)
  config.py                  configuration
  main.py                    routes FastAPI, authentification, frontend, conversations
storage/
  documents/originals/       fichiers originaux (non versionnés)
  chroma/                    index Chroma (non versionné)
tests/                       tests unitaires et d'intégration
.env.example                 modèle de configuration
```

Principaux scripts :

| Script | Rôle |
|---|---|
| `scripts/import_existing.py` | Importe `data/documents/` ; option `--index` |
| `scripts/manage_users.py` | Crée, liste, désactive, révoque et supprime les utilisateurs |
| `scripts/reconcile_index.py` | Contrôle la cohérence PostgreSQL / Chroma |
| `scripts/quality_gate.py` | Lance la suite de tests locale |
| `scripts/eval_retrieval.py` | Recall / MRR dense et hybride |
| `scripts/eval_generation.py` | Génération et réponses à côté des réponses attendues |
| `scripts/eval_structured_tools.py` | Vérifie les faits Excel (Q06, Q09, Q11, Q12, Q13, X24-X26) |
| `scripts/eval_agent.py` | Audit des plans et évaluation de bout en bout de l'agent |
| `scripts/eval_security.py` | Audit déterministe de l'authentification et de l'ACL |
| `scripts/eval_grounding.py` | Audit déterministe du grounding et du nettoyage d'outil |
| `scripts/eval_essential.py` | Évaluation essentielle (Recall@5, MRR@5, RAGAS, citations, abstention, temps) |
| `scripts/baseline.py` | Baseline Phase 0 (retrieval, hashes, configuration) |

---

## 11. Configuration

Copier `.env.example` vers `.env` pour personnaliser. `.env` est ignoré par Git.

| Variable | Défaut | Rôle |
|---|---|---|
| `DATABASE_URL` | `postgresql://atlastech:atlastech@localhost:5433/atlastech` | Connexion PostgreSQL |
| `EMBEDDING_BACKEND` | `ollama` | `ollama` ou `sentence-transformers` |
| `OLLAMA_URL` | `http://localhost:11434` | Adresse Ollama |
| `OLLAMA_EMBED_MODEL` | `bge-m3` | Modèle d'embeddings |
| `EMBEDDING_MODEL` | `intfloat/multilingual-e5-small` | Modèle si backend `sentence-transformers` |
| `CHROMA_DIR` | vide (`storage/chroma`) | Dossier de l'index Chroma |
| `AUTO_INDEX` | `true` | Indexation automatique après upload |
| `OLLAMA_LLM_MODEL` | `mistral:7b` | Modèle de génération |
| `LLM_NUM_CTX` | `4096` | Fenêtre du modèle |
| `LLM_MAX_TOKENS` | `600` | Longueur maximale de la réponse |
| `LLM_TIMEOUT` | `900` | Délai maximal d'une réponse en secondes |
| `QUESTION_MAX_CHARS` | `1000` | Longueur maximale d'une question |

Sous Windows, si `ollama` n'est pas reconnu dans le terminal, utiliser le chemin de l'application :
`& "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe"`. Les scripts passent par `http://localhost:11434` et fonctionnent même sans cette commande.

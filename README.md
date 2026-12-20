# AtlasTech Enterprise Agentic RAG : Phase 1, gestion documentaire

Cette phase permet d'envoyer des documents à l'application, de les valider, de les classer et de les enregistrer
(fichier dans `storage/`, informations dans PostgreSQL). Rien d'autre n'est développé pour l'instant.

## Installation

Prérequis : **Miniconda** (https://docs.anaconda.com/miniconda/install/) et **Docker Desktop**.
Sous Windows, utiliser **Miniconda Prompt** (ou Anaconda Prompt) si `conda` n'est pas reconnu dans PowerShell.

```
conda create -n atlastech python=3.11 -y
conda activate atlastech
python -m pip install -r requirements.txt
```

Le fichier `.env` est déjà configuré (`DATABASE_URL`, port 5433). Il n'y a rien à copier.

## Lancer

```
docker compose up -d                                   # PostgreSQL (port 5433)
python -m uvicorn src.main:app --reload                # API : http://127.0.0.1:8000/docs
python -m scripts.import_existing                      # optionnel : importe data/documents/
```
La table `documents` est créée automatiquement au démarrage de l'API.

## Tester dans Postman

| Action | Requête |
|---|---|
| Envoyer un document | `POST http://127.0.0.1:8000/documents/upload` : Body > form-data, clé `file` (type File) |
| Lister | `GET /documents` (filtres : `?category=HR`, `?status=stored`) |
| Voir un document | `GET /documents/{document_id}` |
| Corriger la classification | `PATCH /documents/{document_id}` : Body > raw > JSON, ex. `{"category": "Finance", "version": "2.0"}` |
| Supprimer | `DELETE /documents/{document_id}` |

Codes de réponse : 201 ajouté, 400 fichier vide, 409 doublon, 413 trop gros, 415 format refusé, 422 fichier corrompu.

Voir les données dans PostgreSQL :
```
docker exec -it atlastech_postgres psql -U atlastech -d atlastech -c "SELECT original_filename, title, category, version, status FROM documents;"
```

Tests automatiques (sans Docker) :
```
python -m pytest tests/test_document_management.py tests/test_upload_api.py -v
```

## Ce qui a été fait, et comment

Pour chaque fichier envoyé, `src/document_management/upload.py` exécute ces 9 étapes dans l'ordre :

| # | Étape | Comment (fichier) |
|---|---|---|
| 1 | Upload | `POST /documents/upload` reçoit le fichier (`src/main.py`) |
| 2 | Validation | Format accepté (PDF, DOCX, TXT, XLSX, CSV), 20 Mo maximum, fichier non vide, fichier qui s'ouvre vraiment (`validation.py`) |
| 3 | Doublons | Calcul du SHA-256 ; si le hash existe déjà en base, refus avec 409 (`metadata.py`, `db.py`) |
| 4 | Identifiant | UUID généré automatiquement (`metadata.py`) |
| 5 | Métadonnées | Titre (propriétés du fichier, sinon nom), version ("Version 4.0"), date ("Effective 1 January 2026"), type (Handbook, Policy...) (`metadata.py`) |
| 6 | Classification | Préfixe du nom (`HR_`, `IT_`, `FIN_`, `PROJ_`, `GEN_`), sinon analyse du contenu par mots-clés, sinon `General`. Correction manuelle avec `PATCH` (`categorization.py`) |
| 7 | Stockage | Original enregistré sous `storage/documents/originals/<uuid>.<ext>` |
| 8 | PostgreSQL | Métadonnées enregistrées dans la table `documents` avec `status = stored` (`db.py`, `database/init.sql`) |
| 9 | Prêt | `stored` = document validé, prêt pour l'étape suivante |

Le dossier `originals/` sépare les fichiers d'origine, jamais modifiés, de ce qui sera produit plus tard à partir d'eux.
Le nom technique du fichier est son UUID : deux fichiers avec le même nom ne se mélangent jamais.

Catégories : HR, IT, Finance, Projects, General. Statuts prévus : `stored`, `processing`, `indexed`, `failed`.

## Structure

```
data/                       documents d'exemple (import optionnel), données structurées, évaluation
database/init.sql           table documents
scripts/import_existing.py  importe data/documents/ dans l'application
src/main.py                 API (routes)
src/config.py               configuration
src/document_management/    validation, métadonnées, catégorisation, upload, base de données
storage/documents/          fichiers stockés (originals/ créé automatiquement)
tests/                      tests de cette phase et vérification du dataset
docker-compose.yml          PostgreSQL
```

---

---

# Phase 2 : préparation des documents pour le RAG

Cette phase transforme les documents enregistrés en phase 1 (**PDF et Excel**) en **segments vectorisés**, prêts à être
indexés puis recherchés. Étapes développées : extraction, nettoyage, découpage, embeddings. Le stockage des vecteurs
(index) et la recherche ne sont pas encore développés.

```
PDF   -> extraction page par page -> nettoyage -> découpage -> embeddings
Excel -> une phrase par ligne     ----------------^ (mêmes étapes)
```

## Installation (en plus de la phase 1)

Prérequis : **Ollama** (https://ollama.com). Puis :

```
ollama pull bge-m3                            # modèle d'embeddings (environ 1,2 Go, une seule fois)
conda activate atlastech
python -m pip install -r requirements.txt
```

Réglages optionnels dans `.env` : `EMBEDDING_BACKEND` (`ollama` par défaut), `OLLAMA_URL`, `OLLAMA_EMBED_MODEL`.

## Ce qui a été fait, et comment (`src/ingestion/`)

| # | Étape | Comment (fichier) |
|---|---|---|
| 1 | Extraction PDF | Texte de chaque page avec son numéro ; un titre est repéré quand la police est grasse et plus grande que le texte (niveau 1 : titre du document, niveau 2 : section) (`extraction.py`) |
| 1b | Extraction Excel | Une feuille = une « page » ; chaque ligne du tableau devient une phrase autonome `[Feuille] Colonne: valeur; ...` ; la feuille « Notes » donne des lignes `clé: valeur` (`extraction_excel.py`) |
| 2 | Nettoyage (PDF) | Suppression des en-têtes et pieds de page répétés (détectés par position), puces `(cid:127)` remplacées, espaces normalisés (`cleaning.py`) |
| 3 | Découpage | Segments de 400 tokens environ (500 au maximum), 15 % de chevauchement, coupés aux limites de sections. Excel : 250 tokens, sans chevauchement. Chaque segment garde document, titre, section, pages, type de source (`chunking.py`) |
| 3b | Point d'entrée | `build_chunks(chemin, document_id, titre)` choisit l'extracteur selon l'extension (`loader.py`) |
| 4 | Embeddings | Modèle `bge-m3` servi par Ollama, vecteurs de **1024** nombres normalisés (`embeddings.py`) |

Chaque segment fournit :
- `citation` : la source à afficher avec une réponse, par exemple `Employee Handbook, p. 3, 11. Annual leave`, ou `projects, feuille Projects` pour un Excel ;
- `embedding_text` : le texte envoyé au modèle (titre du document + texte), pour retrouver les questions qui citent le document. Le texte stocké reste inchangé.

### Pourquoi ces choix

- **Page et section conservées** : la réponse finale doit citer sa source.
- **Nettoyage des en-têtes et pieds de page** : répétés sur chaque page, ils pollueraient la recherche.
- **Découpage par sections** : un segment ne mélange jamais deux sujets. Les sections de ces PDF étant courtes, beaucoup de segments font moins de 300 tokens : c'est voulu, pour des citations précises.
- **Chevauchement de 15 %** (PDF) : une idée coupée entre deux segments reste compréhensible.
- **Excel en phrases autonomes** : chaque ligne porte ses noms de colonnes, donc un segment se comprend seul.
- **Ollama et `bge-m3`** : multilingue (documents en anglais, questions possibles en français), local, sans clé d'API et sans envoyer les documents à un service externe. Sur ce poste Windows, la stratégie de contrôle d'application bloquait les bibliothèques compilées de `sentence-transformers` (`regex`, `scikit-learn`) ; Ollama est une application à part, donc le problème ne se pose pas. `sentence-transformers` reste disponible avec `EMBEDDING_BACKEND=sentence-transformers`.
- **Le même modèle pour les segments et les questions** : deux modèles donnent des vecteurs incomparables, sans erreur visible. En changeant de modèle, supprimer l'index (`storage/chroma/`) et tout réindexer.

## Utilisation

```python
from src.ingestion.loader import build_chunks
from src.ingestion.embeddings import embed_chunks, get_embedder

chunks = build_chunks("data/documents/hr/02_Employee_Handbook.pdf", document_id="test", title="Employee Handbook")
vecteurs = embed_chunks(chunks)                                  # un vecteur par segment
question = get_embedder().embed_query("How many days of annual leave do I get?")
print(chunks[0].citation)
```

## Tester

Tests automatiques (sans Docker, sans Ollama : les appels sont simulés) :
```
python -m pytest tests/test_ingestion_extraction.py tests/test_ingestion_chunking.py tests/test_ingestion_excel.py tests/test_ingestion_embeddings.py -v
```

Voir les segments tels qu'ils seront indexés :
```
python -c "from src.ingestion.loader import build_chunks; [print(c.citation, '|', c.n_tokens, 'tokens') for c in build_chunks('data/documents/hr/02_Employee_Handbook.pdf', 'test', 'Employee Handbook')[:8]]"
```

Tester les embeddings (Ollama lancé et `bge-m3` installé) :
```
python -c "from src.ingestion.embeddings import get_embedder; e=get_embedder(); v=e.embed_passages(['Full-time employees receive 24 working days of paid annual leave per year.','Passwords must be at least 14 characters long.']); q=e.embed_query('How many vacation days do I get?'); print(len(v[0]), [round(sum(a*b for a,b in zip(q,x)),2) for x in v])"
```

Résultat obtenu : `1024 [0.62, 0.49]`. Test sur trois questions et trois phrases (la bonne phrase est toujours en tête) :

| Question | Phrase retrouvée | Score (suivant) |
|---|---|---|
| How many vacation days do I get? | congés annuels (24 working days) | 0.62 (0.53) |
| Combien de jours de congés ai-je ? | congés annuels (24 working days) | 0.60 (0.51) |
| How long must my password be? | mots de passe (14 characters) | 0.81 (0.52) |

La question en français retrouve la phrase en anglais : le modèle est bien multilingue. Les scores de `bge-m3` sont resserrés (une phrase sans rapport atteint 0.44 à 0.53) : seul le **classement** est interprétable. Un seuil de refus (« je ne sais pas ») devra être calibré sur `data/evaluation/questions_answers.json`. Ce test ne porte que sur trois phrases : la qualité sur l'ensemble des documents sera validée avec l'index.

## Limites connues

- **Formats : PDF et Excel (.xlsx) seulement.** DOCX, TXT et CSV, acceptés à l'upload en phase 1, ne sont pas indexés (erreur explicite) : le corpus ne contient que des PDF et des Excel.
- **Excel** : la recherche retrouve une information précise, mais ne sait pas **calculer** (totaux, tâches en retard, classements). Ces questions (6 sur 20 dans le jeu d'évaluation) seront traitées par un outil `pandas` dédié, utilisé par un agent.
- Les **tableaux** des PDF sont lus comme du texte, ligne par ligne. Piste : `pdfplumber.extract_tables()`.
- Les PDF **scannés** (sans texte) ne sont pas pris en charge. Piste : OCR (Tesseract), non nécessaire pour le corpus actuel.
- Les vecteurs ne sont pas encore stockés : l'index vectoriel est l'étape suivante.
- Le premier appel à Ollama est plus lent (chargement du modèle en mémoire).

## Structure ajoutée

```
src/ingestion/extraction.py        lecture des PDF page par page, repérage des titres
src/ingestion/extraction_excel.py  lecture des Excel (une phrase par ligne)
src/ingestion/cleaning.py          suppression des en-têtes, pieds de page et caractères parasites
src/ingestion/chunking.py          découpage en segments avec métadonnées, citation, embedding_text
src/ingestion/loader.py            fichier -> segments, selon le format
src/ingestion/embeddings.py        textes -> vecteurs (Ollama ou sentence-transformers)
tests/test_ingestion_*.py          tests de la phase 2
```
## Index vectoriel (Chroma)

Les segments vectorisés sont rangés dans un **index Chroma** local (`storage/chroma/`, non versionné). Pour chaque segment,
Chroma conserve le **vecteur** (pour chercher), le **texte** (pour le donner au LLM) et les **métadonnées** : document,
titre, section, pages (ou numéro de feuille), catégorie, type de source et `citation`.

| Élément | Choix | Pourquoi |
|---|---|---|
| Base vectorielle | Chroma (`PersistentClient`) | Locale, sans serveur, les données restent sur le disque entre deux lancements |
| Similarité | Cosinus | Adaptée aux vecteurs normalisés ; score proche de 1 = sens proche |
| Écriture | `upsert` | Relancer l'indexation ne crée pas de doublons |
| Suppression | `delete_document(document_id)` | Avant une réindexation ou à la suppression d'un document, pour ne pas garder d'anciens segments |
| Filtres | par `category` et par `document_id` | Restreindre la recherche (ex. questions RH) |
| Sécurité du modèle | `embedding_model` enregistré dans chaque segment | L'index refuse de mélanger deux modèles (`IndexMismatchError`) : les vecteurs ne seraient pas comparables |

```python
from src.ingestion.indexing import VectorStore
from src.ingestion.loader import build_chunks

store = VectorStore()
store.add_chunks(build_chunks("data/documents/hr/02_Employee_Handbook.pdf", "handbook", "Employee Handbook"), category="HR")
for hit in store.search("How many days of annual leave do I get?", k=3, category="HR"):
    print(hit["score"], hit["citation"])
```

### Installation et test

```
python -m pip install -r requirements.txt          # ajoute chromadb
python -m pytest tests/test_ingestion_indexing.py -v
python -m scripts.demo_index                       # Ollama lancé : indexe les 12 documents et pose 4 questions
python -m scripts.demo_index "ta question"
```

Le script de démonstration écrit dans `storage/chroma_demo/` (index séparé, non versionné) et affiche pour chaque question
les 3 meilleurs segments avec leur score et leur citation.

Changer de modèle d'embeddings impose de supprimer le dossier de l'index et de tout réindexer.

---

# Phase 3, étape 7 : l'upload alimente l'index

Avant, l'index Chroma n'était rempli que par le script de démonstration. Maintenant, **chaque document envoyé est indexé
automatiquement** et l'état est visible dans PostgreSQL.

```
POST /documents/upload  ->  201, status = stored     (réponse immédiate)
        └─ tâche de fond :  processing  ->  indexed    (chunk_count = nombre de segments)
                                         ->  failed     (index_error = la raison)
```

| Événement | Ce qui se passe | Où |
|---|---|---|
| Upload d'un PDF ou XLSX | extraction, découpage, embeddings, écriture dans Chroma avec l'**UUID** du document et sa catégorie | `src/ingestion/pipeline.py` |
| Upload d'un DOCX, TXT ou CSV | stocké mais non indexable : `status = failed`, `index_error` explicite | idem |
| Ollama arrêté, PDF sans texte... | `status = failed`, aucun segment à moitié écrit dans l'index | idem |
| `POST /documents/{id}/index` | (ré)indexe : à utiliser après un `failed`. Sans doublons (anciens segments supprimés d'abord) | `src/main.py` |
| `DELETE /documents/{id}` | supprime les segments de Chroma **puis** PostgreSQL et le fichier. Si Chroma échoue : rien n'est supprimé (erreur 500), on peut réessayer | `src/main.py` |
| `PATCH` de la catégorie | met à jour les métadonnées dans Chroma, sans recalculer les vecteurs | `pipeline.sync_after_update` |
| `PATCH` du titre | réindexation (le titre est dans les citations et dans le texte vectorisé) | idem |
| Document supprimé pendant son indexation | les segments écrits entre-temps sont retirés | `pipeline.index_document` |

Base existante : les colonnes `chunk_count` et `index_error` sont ajoutées automatiquement au démarrage de l'API
(`ALTER TABLE ... IF NOT EXISTS`), sans perdre de données.

Réglage : `AUTO_INDEX=false` dans `.env` désactive l'indexation automatique (upload seul, indexation à la demande).

```
ollama serve                                   # Ollama doit tourner, bge-m3 installé
python -m uvicorn src.main:app --reload
python -m scripts.import_existing --index      # importe data/documents/ puis indexe chaque document
```

Suivre l'état : `GET /documents?status=indexed`, `?status=failed`. Dans PostgreSQL :
```
docker exec -it atlastech_postgres psql -U atlastech -d atlastech -c "SELECT original_filename, status, chunk_count, index_error FROM documents;"
```

Tests (sans Docker ni Ollama) : `python -m pytest tests/test_indexing_pipeline.py -v`

Limites connues : l'indexation de fond s'exécute dans le processus de l'API (suffisant ici ; une file de tâches type Celery
serait l'étape suivante en production). Les fichiers Excel de `data/structured_data/` ne passent pas par `import_existing`.

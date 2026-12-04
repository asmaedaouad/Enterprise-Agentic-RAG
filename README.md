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

# AtlasTech Enterprise Agentic RAG

**Multi-Agent Assistant for Internal Business Tasks** : projet académique.

## Objectif
Construire un assistant interne qui répond aux questions des employés (RH, IT, Finance, Gestion de projet) à partir des documents de l'entreprise, en **citant ses sources**. À terme : un agent coordinateur qui envoie chaque question à des agents spécialisés. Toute action qui modifie une donnée doit être validée par un humain.

AtlasTech Solutions est une **entreprise fictive** de services numériques (165 employés). Toutes les données sont inventées. Les documents sont en anglais.

## Les données
### Documents PDF (`data/documents/`)
| Dossier | Fichier | Contenu |
|---|---|---|
| company | 01_Company_Profile | Entreprise, services, organisation, contacts |
| hr | 02_Employee_Handbook | Règles : congés, télétravail, avantages, discipline |
| hr | 03_HR_Procedures | Démarches : recrutement, intégration, demandes de congé |
| it | 04_IT_Security_Policy | Mots de passe, accès, incidents, sauvegardes |
| finance | 05_Finance_Expense_Policy | Approbations, voyages, notes de frais, achats |
| projects | 06_Project_Management_Guide | Cycle de projet, risques, changements, statut Red/Amber/Green |
| meetings | Meeting_01_Project_Kickoff | Lancement d'Atlas Assist (15/09/2026) |
| meetings | Meeting_02_Project_Review | Revue : retard et demande de changement (17/11/2026) |
| meetings | Meeting_03_IT_Incident | Revue d'un incident de phishing (25/11/2026) |

### Données structurées (`data/structured_data/`)
| Fichier | Lignes | ID | Liens |
|---|---|---|---|
| employees.xlsx | 20 (échantillon) | `ATS-001` | `Manager ID` vers un employé |
| projects.xlsx | 8 | `PRJ-2026-014` | `Sponsor ID`, `Project Manager ID` vers un employé |
| tasks.xlsx | 40 | `TSK-001` | `Project ID` vers un projet, `Assignee ID` vers un employé |

La feuille `Notes` de chaque fichier explique les calculs. Statuts des tâches : `Not Started`, `In Progress`, `Blocked`, `Done`.

### Évaluation (`data/evaluation/questions_answers.json`)
20 questions : 5 simples, 5 multi-documents, 5 d'extraction/analyse, 5 sans réponse. **Ne jamais indexer ce dossier.**

## À savoir
- Date de référence : **4 décembre 2026**.
- « RAG » a deux sens : *Retrieval-Augmented Generation* et le statut *Red/Amber/Green*.
- Les comptes rendus montrent le statut à la date de la réunion ; `tasks.xlsx` est plus récent.
- Atlas Assist : budget initial 185 000 EUR, révisé 193 000 EUR.
- Les numéros de décisions et d'actions ne sont pas continus (par exemple A-06 puis A-14) : les réunions intermédiaires ne sont pas dans le dataset.
- `employees.xlsx` contient des données personnelles : il n'est pas indexé tant qu'il n'y a pas de contrôle d'accès.

## Structure du projet
```
data/                      documents, données structurées, évaluation
notebooks/01_simple_rag.ipynb   vide, à remplir
src/document_processing/   vide : lecture et chunking
src/embeddings/            vide : vectorisation
src/retrieval/             vide : recherche
src/generation/            vide : prompt et LLM
database/init.sql          vide : schéma SQL
tests/                     vérification du dataset
.env                       configuration (ne pas partager)
requirements.txt           dépendances
```

## Installation et tests
Il faut Python 3.10 ou plus récent. Ouvrir un terminal **dans le dossier du projet**.

Windows (PowerShell) :
```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest -v
```
macOS / Linux :
```
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -v
```
Résultat attendu : tous les tests sont `PASSED`.

Un seul fichier ou un seul test (remplacer `python` par le chemin ci-dessus) :
```
python -m pytest tests/test_structured_data.py -v
python -m pytest -k meeting -v
```
Notebook :
```
.venv\Scripts\python -m jupyter notebook notebooks/01_simple_rag.ipynb     (Windows)
.venv/bin/python -m jupyter notebook notebooks/01_simple_rag.ipynb         (macOS / Linux)
```

## Étapes
- [x] 1. Dataset préparé et vérifié
- [ ] 2. Lire les PDF et les Excel
- [ ] 3. Découper en chunks
- [ ] 4. Créer les embeddings
- [ ] 5. Rechercher les passages
- [ ] 6. Générer une réponse avec un LLM et citer les sources
- [ ] 7. Évaluer avec les 20 questions
- [ ] 8. Ajouter les agents et le contrôle d'accès

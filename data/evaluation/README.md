# Jeux de questions d'évaluation

| Jeu | Fichier | Questions | Contenu |
|---|---|---|---|
| `base` | `questions_answers.json` | Q01 à Q20 | 5 simples, 5 multi-documents, 5 extraction et calcul, 5 sans réponse |
| `extra` | `questions_extra.json` | X01 à X31 | 26 questions de lecture directe (la réponse est écrite dans un document), 5 sans réponse |
| `all` | les deux | 51 | |

Format commun : `id`, `category`, `question`, `expected_answer`, `source_documents`, `answerable`.
Le jeu `extra` ajoute deux champs de contrôle, vérifiés par `tests/test_evaluation_extra.py` :

- `evidence` : le texte qui prouve la réponse. Il doit exister dans le document source (préfixe `re:` = expression régulière, utilisée pour relier une valeur à sa ligne Excel) ;
- `absent_terms` (questions sans réponse) : mots qui ne doivent figurer dans **aucun** document. Ces questions parlent d'un sujet voisin d'un vrai sujet (par exemple le mariage d'un enfant, alors que le Handbook décrit seulement le congé de mariage de l'employé) : elles testent que le modèle refuse au lieu de répondre avec le fait voisin.

Si un document change, le test indique quelle question n'est plus valable.

## Lancer

```
python -m scripts.eval_retrieval --set extra            # recherche seule : quelques secondes, sans modèle de langage
python -m scripts.eval_retrieval --set all --compare    # dense contre hybride sur les 51 questions
python -m scripts.eval_generation --set extra --ids X01,X15      # génération : 1 à 5 minutes par question sur processeur
python -m scripts.eval_generation --set all                      # les 51 questions : plusieurs heures, à laisser tourner
python -m scripts.eval_essential                                # évaluation essentielle : Recall@5, MRR@5, RAGAS, citations, abstention, temps
python -m scripts.eval_essential --skip-ragas                   # même chose sans le juge RAGAS (plus rapide)
```

État au 22 décembre 2026 : `scripts/eval_essential.py` est prêt, mais aucun rapport `essential_eval_*.json` n'a encore été produit.

Les résultats de la génération sont enregistrés dans `data/evaluation/results/` avec le nom du jeu, du modèle et de `k`.

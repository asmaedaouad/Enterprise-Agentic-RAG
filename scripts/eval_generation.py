"""Note la génération (étape 2) sur les 20 questions d'évaluation (data/evaluation/questions_answers.json).

Ce qui se mesure SANS juge humain :
- questions sans réponse (Q16-Q20) : le modèle dit-il « je n'ai pas trouvé » (REFUS-OK) ou invente-t-il (INVENTE) ?
- questions avec réponse : le modèle refuse-t-il à tort ? cite-t-il les bons documents ? retrouve-t-il les chiffres attendus ?
- le temps de chaque réponse.
Ce qui reste à lire par un humain : la justesse du texte. Chaque réponse est donc enregistrée à côté de la réponse
attendue dans un fichier JSON (data/evaluation/results/).

Usage : python -m scripts.eval_generation --ids Q02,Q16        (2 questions : le test le plus rapide)
        python -m scripts.eval_generation                     (les 20 questions : long sur CPU)
        python -m scripts.eval_generation --model mistral-nemo   (autre modèle, pour comparer)
        python -m scripts.eval_generation --set extra --ids X01,X15   (jeu élargi : base, extra ou all)
        python -m scripts.eval_generation --ask "Combien de jours de congés ai-je ?"
Prérequis : PostgreSQL et Ollama lancés, documents indexés. Ne modifie rien (sauf le fichier de résultats)."""
import argparse
import json
import re
import sys
import time
from typing import Callable

from scripts.questions import SETS, load_questions
from src.config import BASE_DIR
from src.generation.generator import answer_question, looks_like_soft_refusal
from src.retrieval.retriever import DEFAULT_K, DEFAULT_MODE, MODES

QUESTIONS_FILE = BASE_DIR / "data" / "evaluation" / "questions_answers.json"
RESULTS_DIR = BASE_DIR / "data" / "evaluation" / "results"

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def numbers_in(text: str) -> set[str]:
    """Les nombres d'un texte, écrits de façon comparable : 8,000 = 8 000 = 8000 ; 11.6 = 11,6."""
    text = re.sub(r"(?<=\d)[\s\u202f\u00a0](?=\d{3}\b)", "", text)
    found = set()
    for token in _NUMBER.findall(text):
        token = token.replace(",", "") if re.fullmatch(r"\d{1,3}(,\d{3})+", token) else token.replace(",", ".")
        found.add(token.rstrip("0").rstrip(".") if "." in token else token)
    return found


def evaluate(questions: list[dict], ask: Callable[[str], dict], doc_names: dict[str, str]) -> dict:
    """ask(question) -> résultat de answer_question. doc_names : document_id -> nom de fichier."""
    rows = []
    for q in questions:
        res = ask(q["question"])
        cited = []
        for s in res["sources"]:
            name = doc_names.get(s["document_id"], s["document_id"])
            if name not in cited:
                cited.append(name)
        expected = set(q["source_documents"])
        row = {"id": q["id"], "category": q["category"], "question": q["question"], "answerable": q["answerable"],
               "expected_answer": q["expected_answer"], "answer": res["answer"], "raw": res["raw"],
               "refused": res["refused"], "cited_files": cited, "expected_files": sorted(expected),
               "warnings": res["warnings"], "seconds": res["seconds"], "prompt_tokens": res["prompt_tokens"],
               "output_tokens": res["output_tokens"]}
        if expected:
            wanted = numbers_in(q["expected_answer"])
            row["numbers_expected"] = len(wanted)
            row["numbers_found"] = len(wanted & numbers_in(res["raw"])) if wanted else 0
            row["cited_any"] = bool(expected & set(cited))
            row["cited_all"] = expected <= set(cited)
        else:
            row["soft_refusal"] = (not res["refused"]) and looks_like_soft_refusal(res["raw"])
        rows.append(row)

    ans = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"]]
    times = [r["seconds"] for r in rows if r["seconds"]]
    n_num = sum(r["numbers_expected"] for r in ans)
    summary = {
        "n_answerable": len(ans), "n_unanswerable": len(unans),
        "wrongly_refused": sum(r["refused"] for r in ans),
        "with_citation": sum(not r["refused"] and "no_citation" not in r["warnings"] for r in ans),
        "cited_any": sum(r["cited_any"] for r in ans), "cited_all": sum(r["cited_all"] for r in ans),
        "numbers_found": sum(r["numbers_found"] for r in ans), "numbers_expected": n_num,
        "refused_ok": sum(r["refused"] for r in unans),
        "soft_refusal": sum(r["soft_refusal"] for r in unans),
        "invented": sum(not r["refused"] and not r["soft_refusal"] for r in unans),
        "invalid_citations": sum("invalid_citation" in r["warnings"] for r in rows),
        "context_full": sum("context_full" in r["warnings"] for r in rows),
        "seconds_avg": round(sum(times) / len(times), 1) if times else 0.0, "seconds_max": max(times, default=0.0),
    }
    return {"rows": rows, "summary": summary}


def _status(row: dict) -> str:
    if not row["answerable"]:
        return "REFUS-OK" if row["refused"] else "REFUS-IMPLICITE" if row["soft_refusal"] else "INVENTE"
    if row["refused"]:
        return "REFUS-A-TORT"
    return "SANS-CITATION" if "no_citation" in row["warnings"] else "REPONSE"


def print_report(result: dict, meta: dict) -> None:
    s = result["summary"]
    print(f"\nGeneration : modele {meta['model']}, retrieval {meta['mode']} k = {meta['k']}\n")
    for r in result["rows"]:
        extra = ""
        if r["answerable"] and not r["refused"]:
            extra = f"  docs {'OK' if r['cited_all'] else 'partiel' if r['cited_any'] else 'KO'}" \
                    f"  chiffres {r['numbers_found']}/{r['numbers_expected']}"
        print(f"{r['id']}  {_status(r):15} {r['seconds']:6.1f} s{extra}")
        print(f"      {r['answer'][:150].replace(chr(10), ' ')}")
    na, nu = s["n_answerable"], s["n_unanswerable"]
    print(f"\n--- Questions AVEC reponse ({na}) ---")
    print(f"Refus a tort                         : {s['wrongly_refused']}/{na}   (le but : 0)")
    print(f"Reponse avec au moins une citation   : {s['with_citation']}/{na}")
    print(f"Cite au moins un bon document        : {s['cited_any']}/{na}")
    print(f"Cite tous les bons documents         : {s['cited_all']}/{na}")
    print(f"Chiffres attendus retrouves          : {s['numbers_found']}/{s['numbers_expected']}   (indice, pas une note)")
    print(f"\n--- Questions SANS reponse ({nu}) ---")
    print(f"Refus correct (NOT_FOUND)            : {s['refused_ok']}/{nu}")
    print(f"Refus implicite (phrase, sans le mot): {s['soft_refusal']}/{nu}")
    print(f"Invente une reponse                  : {s['invented']}/{nu}   (le but : 0)")
    print(f"\n--- Divers ---")
    print(f"Numeros de citation inexistants      : {s['invalid_citations']}")
    print(f"Fenetre du modele pleine             : {s['context_full']}   (si > 0 : augmenter LLM_NUM_CTX)")
    print(f"Temps par reponse                    : moyenne {s['seconds_avg']} s, maximum {s['seconds_max']} s")


def _load_questions(which: str = "base") -> list[dict]:
    return load_questions(which)


def main(argv: list[str] | None = None) -> None:
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    parser.add_argument("--mode", choices=MODES, default=DEFAULT_MODE)
    parser.add_argument("--model", help="modele Ollama (defaut : OLLAMA_LLM_MODEL, soit mistral:7b)")
    parser.add_argument("--set", choices=SETS, default="base", help="jeu de questions : base (20), extra (31) ou all (51)")
    parser.add_argument("--ids", help="seulement ces questions, ex. Q02,Q16 ou X01,X15")
    parser.add_argument("--ask", help="pose une question libre et affiche la reponse et ses sources")
    parser.add_argument("--no-save", action="store_true", help="ne pas ecrire le fichier de resultats")
    args = parser.parse_args(argv)

    from src.generation.llm import OllamaLLM, get_llm
    from src.document_management import db

    llm = OllamaLLM(model_name=args.model) if args.model else get_llm()
    doc_names = {d["document_id"]: d["original_filename"] for d in db.list_documents()}
    if not doc_names:
        sys.exit("Aucun document en base : lance l'API et indexe les documents d'abord.")

    def ask(question: str) -> dict:
        return answer_question(question, k=args.k, mode=args.mode, llm=llm)

    if args.ask:
        res = ask(args.ask)
        print(f"\n{res['answer']}\n")
        for s in res["sources"]:
            print(f"  [{s['n']}] {s['citation']}  ({doc_names.get(s['document_id'], '?')})")
        if res["warnings"]:
            print(f"\nAvertissements : {', '.join(res['warnings'])}")
        print(f"\n{res['seconds']} s, {res['prompt_tokens']} tokens lus, {res['output_tokens']} tokens ecrits ({res['model']})")
        return

    questions = _load_questions(args.set)
    if args.ids:
        wanted = {i.strip().upper() for i in args.ids.split(",")}
        questions = [q for q in questions if q["id"] in wanted]
        if not questions:
            sys.exit(f"Aucune question ne correspond a : {args.ids}")
    print(f"{len(questions)} question(s). Sur CPU chaque reponse peut prendre de 30 s a quelques minutes : patience.")
    result = evaluate(questions, ask, doc_names)
    meta = {"model": llm.model_name, "mode": args.mode, "k": args.k, "set": args.set}
    print_report(result, meta)
    if not args.no_save:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        name = f"generation_{args.set}_{llm.model_name.replace(':', '-')}_k{args.k}_{time.strftime('%Y%m%d-%H%M')}.json"
        path = RESULTS_DIR / name
        path.write_text(json.dumps({"meta": meta, **result}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nResultats complets (reponses a cote des reponses attendues) : {path.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()

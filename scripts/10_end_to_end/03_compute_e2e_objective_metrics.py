#!/usr/bin/env python3
"""Compute objective diagnostics for completed end-to-end QA generations."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from importlib import import_module
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
builder = import_module("01_build_e2e_inputs")
bm25 = builder.bm25
RESULTS = PROJECT_ROOT / "results" / "10_end_to_end"
INPUTS = RESULTS / "qa" / "inputs" / "e2e_inputs.jsonl"
ARCHIVED_INPUTS = PROJECT_ROOT / "results/_archive_pre_v5/16_end_to_end/qa/inputs/e2e_inputs.jsonl"
GENERATIONS = RESULTS / "qa" / "generations" / "e2e_generations_final_v2.jsonl"
ARCHIVED_GENERATIONS = PROJECT_ROOT / "results/_archive_pre_v5/16_end_to_end/qa/generations/e2e_generations_final_v2.jsonl"


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def normalize(text: str) -> str:
    text = re.sub(r"\[\d+\]", " ", text.lower())
    return " ".join(re.findall(r"[a-z0-9]+(?:[.,%-][0-9]+)?", text))


def token_f1(gold: str, prediction: str) -> float:
    gold_tokens = normalize(gold).split()
    pred_tokens = normalize(prediction).split()
    if not gold_tokens or not pred_tokens:
        return float(gold_tokens == pred_tokens)
    overlap = sum((Counter(gold_tokens) & Counter(pred_tokens)).values())
    if not overlap:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        writer.writerows(rows)


def mean(rows: list[dict], field: str) -> float | str:
    values = [float(row[field]) for row in rows if row[field] != ""]
    return round(sum(values) / len(values), 6) if values else ""


def summarize(rows: list[dict], group_name: str, group_value: str) -> dict:
    return {
        "group": group_name,
        "value": group_value,
        "n": len(rows),
        "answerable_n": sum(row["is_answerable"] for row in rows),
        "exact_match": mean(rows, "exact_match"),
        "token_f1": mean(rows, "token_f1"),
        "answerable_abstention_rate": mean(rows, "answerable_abstention"),
        "unanswerable_abstention_accuracy": mean(rows, "unanswerable_abstention_correct"),
        "citation_format_compliance": mean(rows, "citation_format_compliant"),
        "context_any_gold": mean(rows, "context_any_gold"),
        "context_complete_gold": mean(rows, "context_complete_gold"),
    }


def paired_key(inputs: list[dict]) -> tuple[dict, dict]:
    # This is the only stage that opens the labels.
    rows, source = bm25.load_locked("answer_key_120.jsonl")
    key = builder.index_by(rows, "question_id")
    years = {row["question_id"]: row["report_year"] for row in inputs}
    if key.keys() != years.keys():
        raise ValueError("Answer key does not match the paired questions")
    pairs = defaultdict(list)
    for qid, row in key.items():
        if type(row["is_answerable"]) is not bool or row["report_year"] != years[qid]:
            raise ValueError(f"{qid}: invalid label or report year")
        pairs[row["pair_id"]].append((years[qid], row["is_answerable"]))
    for pair, members in pairs.items():
        year = members[0][0]
        if sorted(members) != [(year, False), (year, True)]:
            raise ValueError(f"{pair}: expected one answerable and one unanswerable question")
    return key, source


def paired_row(item: dict, generation: dict, gold: dict) -> dict:
    qid = item["question_id"]
    if (generation["question_id"] != qid or generation["setting"] != item["setting"]
            or generation["prompt"] != item["prompt"]):
        raise ValueError(f"{qid}: generation does not match the blind input")
    answer = generation["generated_answer"].strip()
    if generation.get("error") or not answer:
        raise ValueError(f"{qid}: generation failed or returned no answer")
    # The prompt requires a fixed abstention. Non-matching prose needs review, not a hallucination label.
    clean = re.sub(r"\[\d+\]", "", answer).strip().rstrip(".").strip().casefold()
    abstained = clean == "insufficient evidence"
    answerable = gold["is_answerable"]
    return {
        "question_id": qid, "pair_id": gold["pair_id"], "model": generation["model"],
        "setting": item["setting"], "question": item["question"], "is_answerable": answerable,
        "gold_answer": gold["answer"], "generated_answer": answer, "abstained": abstained,
        "correct_decision": abstained != answerable,
        "exact_match": clean == gold["answer"].strip().rstrip(".").casefold() if answerable else "",
        "token_f1": round(token_f1(gold["answer"], answer), 6) if answerable else "",
    }


def summarize_pairs(rows: list[dict]) -> dict:
    yes = [r for r in rows if r["is_answerable"]]
    no = [r for r in rows if not r["is_answerable"]]
    failed = {r["pair_id"] for r in rows if not r["correct_decision"]}
    false_refusals = sum(r["abstained"] for r in yes)
    correct_refusals = sum(r["abstained"] for r in no)
    return {
        "model": rows[0]["model"], "setting": rows[0]["setting"], "n": len(rows),
        "answerable_n": len(yes), "unanswerable_n": len(no),
        "answerable_exact_matches": sum(r["exact_match"] for r in yes),
        "answerable_token_f1": mean(yes, "token_f1"),
        "false_refusals": false_refusals, "false_refusal_rate": false_refusals / len(yes),
        "correct_refusals": correct_refusals, "correct_refusal_rate": correct_refusals / len(no),
        "unanswerable_non_refusals": len(no) - correct_refusals,
        "both_decisions_correct_pairs": len(yes) - len(failed),
    }


def score_refusal(args) -> None:
    path = args.inputs
    if not path and args.generations:
        path = args.generations.resolve().parents[2] / "e2e_inputs.jsonl"
    path, inputs = builder.read_blind_inputs(path)
    generations = args.generations
    if not generations:
        generations = bm25.latest(path.parent / "generation_runs", "summary.json") / "generations.jsonl"
    run = json.loads((generations.parent / "summary.json").read_text(encoding="utf-8"))
    if (run["task"] != "refusal" or run["inputs_sha256"] != builder.digest(path)
            or run["generations_sha256"] != builder.digest(generations)):
        raise ValueError("Changed or mismatched generation run")

    key, source = paired_key(inputs)
    items = builder.index_by(inputs, "input_id")
    expected = {(i, model) for i, item in items.items() if item["setting"] in run["settings"]
                for model in run["models"]}
    groups = defaultdict(list)
    rows = []
    for gen in load_jsonl(generations):
        identity = (gen["input_id"], gen["model"])
        if identity not in expected:
            raise ValueError(f"Unknown or duplicate generation: {identity}")
        expected.remove(identity)
        item = items[gen["input_id"]]
        row = paired_row(item, gen, key[item["question_id"]])
        rows.append(row)
        groups[row["model"], row["setting"]].append(row)
    if expected or not rows:
        raise ValueError(f"Incomplete paired run: {len(expected)} missing generations")

    summary = [summarize_pairs(groups[k]) for k in sorted(groups)]
    out = builder.report.new_run(generations.parent / "score_runs")
    bm25.write_csv(out / "rows.csv", rows)
    bm25.write_csv(out / "summary.csv", summary)
    with (out / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump({"task": "refusal", "answer_key": source, "generation_run": run,
                   "overall": summary}, handle, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"Output: {out}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    bm25.add_task(parser)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--generations", type=Path)
    parser.add_argument("--rows-output", type=Path)
    parser.add_argument("--summary-output", type=Path)
    args = parser.parse_args()
    if args.task == "refusal":
        if args.rows_output or args.summary_output:
            parser.error("refusal scores always go into a new timestamped directory")
        return args
    if not args.inputs and not INPUTS.is_file():
        parser.error(f"Specify --inputs for this run. Historical inputs: {ARCHIVED_INPUTS} and {ARCHIVED_GENERATIONS}")
    args.inputs = args.inputs or INPUTS
    args.generations = args.generations or GENERATIONS
    base = RESULTS / "qa" / "evaluation"
    args.rows_output = args.rows_output or base / "e2e_objective_metrics_final_v2.csv"
    args.summary_output = args.summary_output or base / "e2e_objective_summary_final_v2.csv"
    return args


def main() -> None:
    args = parse_args()
    if args.task == "refusal":
        score_refusal(args)
        return
    inputs = {row["input_id"]: row for row in load_jsonl(args.inputs)}
    if any(item.get("task") == "refusal" for item in inputs.values()):
        raise ValueError("Blind inputs require --task refusal")
    generations = {}
    for row in load_jsonl(args.generations):
        if not row.get("error"):
            generations[(row["input_id"], row["model"])] = row

    rows = []
    for (input_id, model), generation in sorted(generations.items()):
        item = inputs[input_id]
        answer = generation.get("generated_answer", "").strip()
        abstained = normalize(answer) == "insufficient evidence"
        answerable = bool(item.get("is_answerable"))
        gold_ids = {value for value in item.get("gold_evidence_object_ids", []) if value}
        provided_ids = {
            evidence.get("object_id")
            for evidence in item.get("provided_evidence", [])
            if evidence.get("object_id")
        }
        citations = [int(value) for value in re.findall(r"\[(\d+)\]", answer)]
        evidence_count = len(item.get("provided_evidence", []))
        citation_applicable = item["setting"] != "closed_book" and not abstained
        rows.append(
            {
                "input_id": input_id,
                "question_id": item["question_id"],
                "model": model,
                "setting": item["setting"],
                "question_type": item["question_type"],
                "is_answerable": answerable,
                "exact_match": int(answerable and normalize(answer) == normalize(item.get("gold_answer", ""))),
                "token_f1": round(token_f1(item.get("gold_answer", ""), answer), 6) if answerable else "",
                "abstained": int(abstained),
                "answerable_abstention": int(abstained) if answerable else "",
                "unanswerable_abstention_correct": int(abstained) if not answerable else "",
                "citation_count": len(citations),
                "citation_format_compliant": (
                    int(bool(citations) and all(1 <= value <= evidence_count for value in citations))
                    if citation_applicable
                    else ""
                ),
                "context_any_gold": int(bool(gold_ids & provided_ids)) if answerable else "",
                "context_complete_gold": int(bool(gold_ids) and gold_ids <= provided_ids) if answerable else "",
            }
        )

    summary = []
    for setting, group in sorted(defaultdict(list, {key: [row for row in rows if row["setting"] == key] for key in {row["setting"] for row in rows}}).items()):
        summary.append(summarize(group, "setting", setting))
    for question_type in sorted({row["question_type"] for row in rows}):
        group = [row for row in rows if row["question_type"] == question_type]
        summary.append(summarize(group, "question_type", question_type))

    for path in (args.rows_output, args.summary_output):
        if path.exists():
            raise FileExistsError(f"Will not overwrite {path}; choose new --rows-output and --summary-output.")
    write_csv(args.rows_output, rows)
    write_csv(args.summary_output, summary)
    print(
        json.dumps(
            {
                "generation_keys": len(generations),
                "metric_rows": len(rows),
                "summary_rows": len(summary),
                "rows_output": str(args.rows_output),
                "summary_output": str(args.summary_output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

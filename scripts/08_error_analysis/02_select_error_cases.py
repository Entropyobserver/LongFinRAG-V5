"""Select reproducible examples from a completed V5 retrieval error analysis."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from importlib import import_module
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
audit = import_module("08_error_analysis.01_analyze_retrieval_errors")
bm25 = audit.bm25


def select(rows, limit, seed):
    # Stratify failures by method and type. Compare methods only within the same scope.
    failures, comparisons = defaultdict(list), defaultdict(list)
    for row in rows:
        if row["status"] != "complete":
            failures[row["method"], row["status"]].append(row["question_id"])
        comparisons[row["scope"], row["question_id"]].append(row)
    rng = random.Random(seed)
    chosen = {}
    for key, ids in sorted(failures.items()):
        for qid in rng.sample(sorted(ids), min(limit, len(ids))):
            chosen[key[0], qid] = "failure"
    disagreements = defaultdict(list)
    for (scope, qid), group in comparisons.items():
        if {r["status"] == "complete" for r in group} == {True, False}:
            disagreements[scope].append(qid)
    for scope, ids in sorted(disagreements.items()):
        for qid in rng.sample(sorted(ids), min(limit, len(ids))):
            for row in comparisons[scope, qid]:
                chosen[row["method"], qid] = "cross_method"
    return chosen


def review_row(row, question, units, reason):
    top = units[row["top10_ids"][0]]
    return dict(reason=reason, scope=row["scope"], method=row["method"],
                question_id=row["question_id"], question_type=row["question_type"],
                question=question["question"], answer=question["answer"], status=row["status"],
                document_id=question["document_id"], text_pages=json.dumps(row["text_pages"]),
                evidence_groups=json.dumps(question["acceptable_complete_object_id_sets"]),
                missing_by_group=json.dumps(row["missing_by_group"]),
                top1_document=top["document_id"], top1_page=top["page"], top1_text=top["text"],
                top10_ids=json.dumps(row["top10_ids"]), manual_judgment="", notes="")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, help="Defaults to latest completed analysis")
    parser.add_argument("--per-type", type=int, default=3, help="Examples per failure stratum and comparison scope")
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args(argv)
    if args.per_type < 1:
        parser.error("--per-type must be positive")
    run = args.run_dir or bm25.latest(audit.RUNS, "summary.json")
    meta = json.loads((run / "summary.json").read_bytes())
    corpus, bank, sources = bm25.load_inputs()
    units = {u["object_id"]: u for u in corpus}
    questions = {q["question_id"]: q for q in bank}
    path = run / "by_question.jsonl"
    if audit.sha(path) != meta["analysis_sha256"] or any(
        meta["sources"][name]["sha256"] != src["sha256"] for name, src in sources.items()
    ):
        raise ValueError("Changed analysis or V5 inputs")
    with path.open("rb") as stream:
        rows = list(map(json.loads, stream))
    keys = {(m, qid) for m in meta["rankings"] for qid in questions}
    if len(rows) != len(keys) or keys != {(r["method"], r["question_id"]) for r in rows}:
        raise ValueError("Incomplete analysis")
    chosen = select(rows, args.per_type, args.seed)
    cases = []
    for row in sorted(rows, key=lambda r: (r["scope"], r["question_id"], r["method"])):
        key = row["method"], row["question_id"]
        if key in chosen:
            cases.append(review_row(row, questions[key[1]], units, chosen[key]))
    out = audit.report.new_run(run / "case_runs")
    if cases:
        bm25.write_csv(out / "review.csv", cases)
    summary = dict(analysis_sha256=meta["analysis_sha256"], seed=args.seed, per_type=args.per_type,
                   rows=len(cases), questions=len({r["question_id"] for r in cases}),
                   comparison_questions=len({r["question_id"] for r in cases if r["reason"] == "cross_method"}))
    with (out / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(f"{len(cases)} review rows. Output: {out}")
    return out


if __name__ == "__main__":
    main()

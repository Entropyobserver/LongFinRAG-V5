#!/usr/bin/env python3
"""Re-score one completed dense run against the same frozen inputs as BM25."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path


SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
bm25 = import_module("04_bm25.01_evaluate_bm25")
TOP_K = bm25.TOP_K
ROOT = SCRIPTS.parent / "results" / "05_dense"
RUNS = ROOT / "dense_runs"
SUMMARIES = ROOT / "summary_runs"


def new_run(root: Path) -> Path:
    out = root / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    try:
        out.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        # Windows can return the same wall-clock tick for two short runs.
        time.sleep(0.02)
        out = root / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        out.mkdir(parents=True, exist_ok=False)
    return out


def latest_run(task: str = "retrieval") -> Path:
    return bm25.latest(bm25.run_root(RUNS, task), "dense_summary.json")


def check_run(run: Path, name: str, task: str, sources: dict, count: int) -> dict:
    manifest = json.loads((run / f"{name}_summary.json").read_text(encoding="utf-8"))
    if manifest.get("task", "retrieval") != task:
        raise ValueError(f"Different task in {run}")
    for key in sources:
        if manifest["sources"][key]["sha256"] != sources[key]["sha256"]:
            raise ValueError(f"Different {key} version in {run}")
    if manifest["top_k"] != TOP_K or manifest["text_questions"] != count:
        raise ValueError(f"Unexpected run settings in {run}")
    return manifest



def rescore(path: Path, method: str, scope: str, questions: dict, units: dict,
            task: str = "retrieval", *, object_chunks: bool = False) -> list[dict]:
    # Trust the ranking, not cached hit flags or gold IDs.
    rows = []
    seen = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            qid = row["question_id"]
            if qid not in questions or qid in seen or row["method"] != method:
                raise ValueError(f"{path.name}: unexpected or duplicate result for {qid}")
            seen.add(qid)
            question = questions[qid]
            if any(row[key] != question[key] for key in bm25.QUESTION_FIELDS):
                raise ValueError(f"{qid}: question changed")
            hits = row["top_k"]
            if object_chunks:
                # Only a one-object chunk represents a single object retrieval slot.
                for hit in hits:
                    oid = hit["chunk_id"]
                    if (hit["member_object_ids"] != [oid] or hit["member_count"] != 1
                            or hit["pages"] != [hit["center_page"]]):
                        raise ValueError(f"{qid}: not a single-object chunk")
                    hit.update(object_id=oid, page=hit["center_page"])
            if len(hits) != TOP_K or len({hit["object_id"] for hit in hits}) != TOP_K:
                raise ValueError(f"{qid}: expected {TOP_K} distinct hits")
            for rank, hit in enumerate(hits, 1):
                unit = units.get(hit["object_id"])
                if not unit or hit["rank"] != rank or any(
                    hit[key] != unit[key] for key in ("document_id", "report_year", "page", "text")
                ):
                    raise ValueError(f"{qid}: invalid hit at rank {rank}")
                if scope == "report" and unit["document_id"] != question["document_id"]:
                    raise ValueError(f"{qid}: hit outside the requested report")
            rows.append(bm25.scored_row(question, method, hits, task))
    if seen != questions.keys():
        raise ValueError(f"{path.name}: missing {len(questions) - len(seen)} questions")
    return rows


def collect(run: Path, task: str = "retrieval", *, expected: dict | None = None) -> None:
    print(f"Input: {run}")
    corpus, questions, sources = bm25.load_inputs(task)
    settings = check_run(run, "dense", task, sources, len(questions))["settings"]
    if not settings:
        raise ValueError(f"No dense methods in {run}")
    by_id = {q["question_id"]: q for q in questions}
    units = {unit["object_id"]: unit for unit in corpus}
    results = {}
    for method, config in settings.items():
        path = run / f"{method}_topk.jsonl"
        results[method] = rescore(path, method, config["scope"], by_id, units, task)
    if expected is not None and results != expected:
        raise ValueError(f"Saved rankings or recomputed scores differ from this run: {run}")
    root = SUMMARIES.with_name("refusal_summary_runs") if task == "refusal" else SUMMARIES
    bm25.write_summary(new_run(root), "dense", task, results, settings, sources, len(corpus),
                       source_run=str(run.resolve()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    bm25.add_task(parser)
    parser.add_argument("--run-dir", type=Path, help="Defaults to the latest completed dense run.")
    args = parser.parse_args()
    collect(args.run_dir or latest_run(args.task), args.task)

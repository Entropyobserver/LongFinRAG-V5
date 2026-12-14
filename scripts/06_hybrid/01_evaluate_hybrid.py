#!/usr/bin/env python3
"""Fuse BM25 and dense retrieval results with reciprocal rank fusion."""

from __future__ import annotations

import argparse
import hashlib
import math
import sys
from collections import defaultdict
from importlib import import_module
from pathlib import Path


SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
report = import_module("05_dense.02_collect_dense_results")
bm25 = report.bm25
RUNS = SCRIPTS.parent / "results" / "06_hybrid" / "hybrid_runs"
RRF_K = 60


def fuse_pair(bm25_rows: list[dict], dense_rows: list[dict], method: str,
              task: str = "retrieval") -> list[dict]:
    dense_by_qid = {row["question_id"]: row for row in dense_rows}
    fused = []
    for question in bm25_rows:
        dense = dense_by_qid[question["question_id"]]
        scores = defaultdict(float)
        objects = {}
        for source in (question, dense):
            for item in source["top_k"]:
                oid = item["object_id"]
                scores[oid] += 1.0 / (RRF_K + item["rank"])
                objects.setdefault(oid, item)
        # Keep the deduplicated union for later reranking. Only the first ten count here.
        candidates = sorted(scores, key=scores.get, reverse=True)
        best = candidates[:bm25.TOP_K]
        hits = [dict(objects[oid], rank=i, score=scores[oid], rrf_score=scores[oid])
                for i, oid in enumerate(best, 1)]
        fused.append(dict(bm25.scored_row(question, method, hits, task), candidate_object_ids=candidates))
    return fused



def hit_at(result: dict, k: int) -> bool:
    gold_ids = set(result["gold_evidence_object_ids"])
    retrieved = {item["object_id"] for item in result["top_k"][:k]}
    return bool(gold_ids & retrieved)


def page_hit_at(result: dict, k: int) -> bool:
    gold_pages = {page for page in result.get("gold_evidence_pages", []) if page is not None}
    gold_doc = result.get("document_id")
    retrieved_pages = {
        item.get("page")
        for item in result["top_k"][:k]
        if item.get("page") is not None and item.get("document_id") == gold_doc
    }
    return bool(gold_pages & retrieved_pages)


def reciprocal_rank(result: dict) -> float:
    for idx in range(1, len(result["top_k"]) + 1):
        if hit_at(result, idx):
            return 1.0 / idx
    return 0.0


def ndcg_at(result: dict, k: int) -> float:
    gold_ids = set(result["gold_evidence_object_ids"])
    dcg = 0.0
    for idx, item in enumerate(result["top_k"][:k], start=1):
        if item["object_id"] in gold_ids:
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(len(gold_ids), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0


def aggregate(results: list[dict]) -> dict:
    return {
        **bm25.aggregate(results),
        "object_recall_at_1": sum(hit_at(row, 1) for row in results) / len(results),
        "object_recall_at_3": sum(hit_at(row, 3) for row in results) / len(results),
        "object_recall_at_5": sum(hit_at(row, 5) for row in results) / len(results),
        "object_recall_at_10": sum(hit_at(row, 10) for row in results) / len(results),
        "page_recall_at_1": sum(page_hit_at(row, 1) for row in results) / len(results),
        "page_recall_at_3": sum(page_hit_at(row, 3) for row in results) / len(results),
        "page_recall_at_5": sum(page_hit_at(row, 5) for row in results) / len(results),
        "page_recall_at_10": sum(page_hit_at(row, 10) for row in results) / len(results),
        "mrr": sum(reciprocal_rank(row) for row in results) / len(results),
        "ndcg_at_10": sum(ndcg_at(row, 10) for row in results) / len(results),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    bm25.add_task(parser)
    parser.add_argument("--setting", choices=["year", "unrestricted"], default="year")
    parser.add_argument("--bm25-run", type=Path)
    parser.add_argument("--dense-run", type=Path)
    args = parser.parse_args()
    task = args.task
    scope = "report" if args.setting == "year" else "global"
    base = "bm25_year" if scope == "report" else "bm25"
    sparse_dir = args.bm25_run or bm25.latest(bm25.run_root(bm25.OUTPUT_ROOT, task), "bm25_summary.json")
    dense_dir = args.dense_run or report.latest_run(task)

    corpus, questions, sources = bm25.load_inputs(task)
    by_id = {q["question_id"]: q for q in questions}
    units = {unit["object_id"]: unit for unit in corpus}
    report.check_run(sparse_dir, "bm25", task, sources, len(questions))
    dense = report.check_run(dense_dir, "dense", task, sources, len(questions))
    selected = {m: cfg for m, cfg in dense["settings"].items() if cfg["scope"] == scope}
    if not selected:
        raise ValueError(f"No {scope} rankings in {dense_dir}")

    sparse_file = sparse_dir / f"{base}_topk.jsonl"
    sparse = report.rescore(sparse_file, base, scope, by_id, units, task)
    out = report.new_run(bm25.run_root(RUNS, task))
    results, settings = {}, {}
    for name, config in selected.items():
        path = dense_dir / f"{name}_topk.jsonl"
        rows = report.rescore(path, name, scope, by_id, units, task)
        method = f"hybrid_rrf_{base}__{name}"
        results[method] = fuse_pair(sparse, rows, method, task)
        bm25.write_topk(out, method, results[method])
        digest = hashlib.sha256((out / f"{method}_topk.jsonl").read_bytes()).hexdigest()
        settings[method] = {**config, "dense_input": str(path.resolve()), "union_sha256": digest}

    tag = "hybrid" if scope == "report" else "hybrid_unrestricted"
    bm25.write_summary(out, tag, task, results, settings, sources, len(corpus),
                       metrics=aggregate, setting=args.setting, bm25_input=str(sparse_file.resolve()),
                       fusion=f"reciprocal_rank_fusion_k_{RRF_K}")


if __name__ == "__main__":
    main()

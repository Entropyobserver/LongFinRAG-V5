#!/usr/bin/env python3
"""Rerank checked V5 retrieval files. A hybrid file can carry the full RRF union."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from importlib import import_module
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
dense = import_module("05_dense.01_evaluate_dense")
report = dense.report
bm25 = report.bm25
hybrid = import_module("06_hybrid.01_evaluate_hybrid")
RUNS = bm25.PROJECT_ROOT / "results/07_reranker/reranker_runs"
DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def candidates(path, task, sources, questions, units):
    method = path.name.removesuffix("_topk.jsonl")
    tags = ["bm25", "dense", "hybrid", "hybrid_unrestricted"]
    tags = [t for t in tags if (path.parent / f"{t}_summary.json").is_file()]
    if len(tags) != 1 or path.name != f"{method}_topk.jsonl":
        raise ValueError(f"Expected a completed V5 BM25, dense or hybrid ranking: {path}")
    meta = report.check_run(path.parent, tags[0], task, sources, len(questions))
    config = meta["settings"].get(method, {})
    scope = config.get("scope")
    if scope not in ("global", "report"):
        raise ValueError(f"Unknown method or scope: {method}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    rows = report.rescore(path, method, scope, questions, units, task)
    pools = {r["question_id"]: [h["object_id"] for h in r["top_k"]] for r in rows}
    union = "union_sha256" in config
    if union:
        if not tags[0].startswith("hybrid") or config["union_sha256"] != digest:
            raise ValueError(f"Changed hybrid ranking: {path}")
        with path.open("rb") as stream:
            for row in map(json.loads, stream):
                qid = row["question_id"]
                ids = row["candidate_object_ids"]
                if (ids[:bm25.TOP_K] != pools[qid] or not len(set(ids)) == len(ids) <= 2 * bm25.TOP_K
                        or any(oid not in units or (scope == "report" and
                               units[oid]["document_id"] != questions[qid]["document_id"]) for oid in ids)):
                    raise ValueError(f"Invalid candidate union: {qid}")
                pools[qid] = ids
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Ranking changed while reading: {path}")
    return pools, dict(scope=scope, input=str(path.resolve()), input_sha256=digest, source_method=method,
                       pool="rrf_union" if union else "top_10", candidates=sum(map(len, pools.values())))


def rerank(pools, questions, units, model, batch, method, task):
    pairs = [(questions[qid]["question"], units[oid]["text"]) for qid, ids in pools.items() for oid in ids]
    scores = [float(s) for s in model.predict(pairs, batch_size=batch, show_progress_bar=True)]
    if len(scores) != len(pairs) or not all(map(math.isfinite, scores)):
        raise ValueError("Missing or non-finite cross-encoder scores")
    offset, results = 0, []
    for qid, ids in pools.items():
        ranked = sorted(zip(ids, scores[offset:offset + len(ids)]), key=lambda x: x[1], reverse=True)
        offset += len(ids)
        hits = []
        for rank, (oid, score) in enumerate(ranked[:bm25.TOP_K], 1):
            unit = units[oid]
            hits.append(dict(rank=rank, score=score, reranker_score=score, object_id=oid,
                             document_id=unit["document_id"], report_year=unit["report_year"],
                             page=unit["page"], text=unit["text"], object_type=unit.get("object_type"),
                             page_type=unit.get("page_type")))
        results.append(bm25.scored_row(questions[qid], method, hits, task))
    return results


def metrics(rows):
    result = hybrid.aggregate(rows)
    for k in (1, 3, 5):
        result[f"complete_recall_at_{k}"] = sum(
            bool(bm25.matched_group(r["acceptable_complete_object_id_sets"], r["top_k"][:k]))
            for r in rows) / len(rows)
    return result


def load_model(args):
    from sentence_transformers import CrossEncoder

    if args.fp16:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("--fp16 requires CUDA")
    model = CrossEncoder(args.reranker_model, revision=args.revision, local_files_only=args.offline)
    if args.fp16:
        model.model.half()
    return model


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    bm25.add_task(parser)
    parser.add_argument("--inputs", nargs="+", type=Path, help="V5 *_topk.jsonl; default: latest report-scoped hybrid")
    parser.add_argument("--reranker-model", default=DEFAULT_RERANKER)
    parser.add_argument("--revision")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--check", action="store_true", help="Validate inputs without loading a model.")
    parser.add_argument("--output-dir", type=Path, help="New directory only")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    corpus, bank, sources = bm25.load_inputs(args.task)
    questions = {q["question_id"]: q for q in bank}
    units = {u["object_id"]: u for u in corpus}
    paths = args.inputs
    if not paths:
        run = bm25.latest(bm25.run_root(hybrid.RUNS, args.task), "hybrid_summary.json")
        paths = sorted(run.glob("*_topk.jsonl"))
        if not paths:
            raise FileNotFoundError(f"No rankings in {run}")
    pools, settings = {}, {}
    for path in paths:
        pool, cfg = candidates(path, args.task, sources, questions, units)
        method = cfg["source_method"] + "__rerank__" + dense.safe_name(args.reranker_model)
        if method in pools:
            raise ValueError(f"Duplicate method: {method}")
        pools[method] = pool
        settings[method] = dict(cfg, model=args.reranker_model, revision=args.revision,
                                precision="fp16" if args.fp16 else "fp32")
        print(f"{method}: {len(pool)} questions, {cfg['candidates']} candidates ({cfg['pool']})")
    if args.check:
        return
    if args.output_dir:
        out = args.output_dir
        out.mkdir(parents=True, exist_ok=False)
    else:
        out = report.new_run(bm25.run_root(RUNS, args.task))
    model = load_model(args)
    results = {}
    for method, pool in pools.items():
        rows = rerank(pool, questions, units, model, args.batch_size, method, args.task)
        bm25.write_topk(out, method, rows)
        saved = report.rescore(out / f"{method}_topk.jsonl", method, settings[method]["scope"],
                               questions, units, args.task)
        if saved != rows:
            raise ValueError(f"Reranking verification failed: {method}")
        results[method] = rows
    bm25.write_summary(out, "reranker", args.task, results, settings, sources, len(corpus), metrics=metrics)
    return out


if __name__ == "__main__":
    main()

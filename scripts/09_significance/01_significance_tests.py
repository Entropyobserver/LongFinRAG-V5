#!/usr/bin/env python3
"""Paired significance tests for frozen V5 complete-evidence retrieval."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from importlib import import_module
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
chunking = import_module("03_chunking.01_evaluate_chunking")
audit = import_module("08_error_analysis.01_analyze_retrieval_errors")
bm25 = audit.bm25
RUNS = audit.RESULTS / "09_significance/significance_runs"
BUDGETS = chunking.TOKEN_BUDGETS
N_BOOTSTRAP = 10_000
SEED = 13
ALPHA = 0.05


def paired(a, b, n):
    """Sets of successful question IDs, after checking the full denominator."""
    lost, gained = len(a - b), len(b - a)
    discordant = lost + gained
    tail = sum(math.comb(discordant, i) for i in range(min(lost, gained) + 1))
    p = min(1.0, 2 * tail / (1 << discordant))
    # Each paired difference is -1, 0 or 1. Sampling the counts is equivalent
    # to resampling the n questions with replacement.
    probs = [lost / n, gained / n, (n - discordant) / n]
    draws = np.random.default_rng(SEED).multinomial(n, probs, size=N_BOOTSTRAP)
    low, high = np.quantile((draws[:, 1] - draws[:, 0]) / n, [0.025, 0.975])
    return dict(n=n, hits_a=len(a), hits_b=len(b), recall_a=len(a) / n, recall_b=len(b) / n,
                lost=lost, gained=gained, delta_b_minus_a=(gained - lost) / n,
                ci_low=float(low), ci_high=float(high), mcnemar_p=p)


def comparisons(scores, n):
    # A comparison changes exactly one dimension: method OR search scope.
    rows = []
    for (metric, scope, name), (other, target, second) in combinations(scores, 2):
        if metric != other or (scope != target and name != second):
            continue
        if scope != target and scope == "report":
            scope, target = target, scope
        family = "filtering" if scope != target else "chunking"
        if metric == "object_top10":
            if scope != target and name == "bm25" and ("chunk_top10", "global", "object") in scores:
                continue  # The same BM25 filtering contrast is already counted in chunking.
            family = "retriever_filtering" if scope != target else "retrievers"
        stats = paired(scores[metric, scope, name], scores[metric, target, second], n)
        rows.append(dict(family=family, metric=metric, scope_a=scope, scope_b=target,
                         method_a=name, method_b=second, **stats))
    sizes = Counter(r["family"] for r in rows)
    for row in rows:
        size = sizes[row["family"]]
        corrected = min(1.0, row["mcnemar_p"] * size)
        row.update(family_size=size, p_bonferroni=corrected, significant=corrected < ALPHA)
    return rows


def chunk_scores(row, q, chunks, costs, separator, allowed):
    qid = q["question_id"]
    hits = row["top_k"]
    if len(hits) != bm25.TOP_K or len({h["chunk_id"] for h in hits}) != bm25.TOP_K:
        raise ValueError(f"{qid}: expected ten distinct chunks")
    for rank, hit in enumerate(hits, 1):
        original = chunks.get(hit["chunk_id"])
        if (not original or hit["rank"] != rank or any(hit[k] != v for k, v in original.items())
                or not allowed.issuperset(original["member_object_ids"])):
            raise ValueError(f"{qid}: invalid chunk at {rank}")
    prefix = [oid for oid, _, _ in chunking.ranked_objects(hits)]
    groups = q["acceptable_complete_object_id_sets"]

    def complete(ids):
        found = set(ids)
        return any(found.issuperset(group) for group in groups)

    result = {"chunk_top10": complete(prefix)}
    previous, pending = [], None
    for limit in BUDGETS:
        pack = row["token_budgets"][str(limit)]
        ids, nxt = pack["included_object_ids"], pack["next_object_id"]
        # The saved budget stream may extend beyond the first ten chunks.
        shared = min(len(ids), len(prefix))
        if (len(set(ids)) != len(ids) or not allowed.issuperset(ids)
                or ids[:len(previous)] != previous or ids[:shared] != prefix[:shared]
                or (pending and (ids[len(previous)] if len(ids) > len(previous) else nxt) != pending)
                or (len(ids) < len(prefix) and nxt != prefix[len(ids)])):
            raise ValueError(f"{qid}: invalid evidence prefix at {limit}")
        used = sum(costs[oid] for oid in ids) + max(0, len(ids) - 1) * separator
        if (used != pack["tokens_used"] or used > limit
                or (nxt is None and len(ids) != len(allowed))
                or (nxt is not None and (nxt not in allowed or nxt in ids
                    or used + costs[nxt] + (separator if ids else 0) <= limit))):
            raise ValueError(f"{qid}: invalid token budget at {limit}")
        result[f"tokens_{limit}"] = complete(ids)
        previous, pending = ids, nxt
    return result


def load_chunks(run, questions, corpus, sources, tokenizer_path):
    meta = audit.report.check_run(run, "chunking", "retrieval", sources, len(questions))
    if (meta["corpus_units"] != len(corpus) or meta.get("token_budgets") != list(BUDGETS)
            or meta.get("release") != bm25.EVAL_DIR.name):
        raise ValueError("Expected one V5 run with all three token budgets")
    costs, sep, tokenizer = chunking.token_costs(corpus, tokenizer_path)
    for field in ("sha256", "separator", "separator_tokens", "add_special_tokens"):
        if meta["tokenizer"][field] != tokenizer[field]:
            raise ValueError(f"Different tokenizer: {field}")
    all_ids = set(costs)
    by_doc = {}
    for unit in corpus:
        by_doc.setdefault(unit["document_id"], set()).add(unit["object_id"])
    totals = {(r["method"], "chunk_top10"): r["complete_hits_at_10"] for r in meta["overall"]}
    totals.update({(r["method"], f"tokens_{r['token_budget']}"): r["complete_hits"]
                   for r in meta["budget_results"]})
    scores, hashes = {}, {}
    for strategy, build in chunking.BUILDERS.items():
        chunks = {c["chunk_id"]: c for c in build(corpus)}
        for scope, suffix in (("global", ""), ("report", "_year")):
            method = strategy + "_bm25" + suffix
            cfg = meta["settings"].get(method, {})
            if (cfg.get("scope") != ("year" if suffix else "unrestricted")
                    or cfg.get("strategy") != strategy or cfg.get("chunks") != len(chunks)):
                raise ValueError(f"Missing or invalid chunking configuration: {method}")
            path = run / f"{method}_topk.jsonl"
            hashes[path.name] = audit.sha(path)
            seen = set()
            with path.open("rb") as stream:
                for row in map(json.loads, stream):
                    qid = row["question_id"]
                    q = questions.get(qid)
                    if (not q or qid in seen or row["method"] != method
                            or any(row[k] != q[k] for k in bm25.QUESTION_FIELDS)):
                        raise ValueError(f"{path.name}: duplicate or changed question {qid}")
                    seen.add(qid)
                    allowed = by_doc[q["document_id"]] if suffix else all_ids
                    for metric, hit in chunk_scores(row, q, chunks, costs, sep, allowed).items():
                        success = scores.setdefault((metric, scope, strategy), set())
                        if hit:
                            success.add(qid)
            if seen != questions.keys() or audit.sha(path) != hashes[path.name]:
                raise ValueError(f"Incomplete or changed rankings: {path}")
            for metric in ("chunk_top10", *(f"tokens_{b}" for b in BUDGETS)):
                if len(scores[metric, scope, strategy]) != totals[method, metric]:
                    raise ValueError(f"Recomputed recall differs: {method} {metric}")
    return scores, dict(run=str(run.resolve()), manifest_sha256=audit.sha(run / "chunking_summary.json"),
                        rankings=hashes, tokenizer=tokenizer, budgets=BUDGETS)


def add_rankings(paths, scores, questions, units, sources):
    rankings = []
    for path in paths:
        rows, src = audit.analyze(path, questions, units, sources)
        name, scope = src["method"], src["scope"]
        if (path.parent / "chunking_summary.json").exists():
            name = name.removeprefix("object_")
        if scope == "report":
            name = name.replace("_year__", "__").removesuffix("_year")
        key = ("object_top10", scope, name)
        if key in scores:
            raise ValueError(f"Duplicate method and scope: {path}")
        scores[key] = {r["question_id"] for r in rows if r["status"] == "complete"}
        rankings.append(src)
    return rankings


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunking-run", type=Path, help="One complete stage 03 run")
    parser.add_argument("--tokenizer-json", type=Path, help="Local tokenizer matching stage 03")
    parser.add_argument("--inputs", nargs="+", type=Path, help="Object *_topk.jsonl rankings")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--chunking-only", action="store_true")
    mode.add_argument("--rankings-only", action="store_true")
    args = parser.parse_args(argv)
    if args.chunking_only and args.inputs or args.rankings_only and (args.chunking_run or args.tokenizer_json):
        parser.error("Choose inputs for the selected mode only")

    corpus, bank, sources = bm25.load_inputs()
    questions = {q["question_id"]: q for q in bank}
    units = {u["object_id"]: u for u in corpus}
    scores, chunk_info, rankings = {}, None, []
    if not args.rankings_only:
        run = args.chunking_run or bm25.latest(chunking.OUTPUT_ROOT, "chunking_summary.json")
        scores, chunk_info = load_chunks(run, questions, corpus, sources, args.tokenizer_json)
    if not args.chunking_only:
        paths = args.inputs or audit.discover(include_chunking=args.rankings_only)
        rankings = add_rankings(paths, scores, questions, units, sources)
        if chunk_info and rankings:
            for scope in ("global", "report"):
                scores.setdefault(("object_top10", scope, "bm25"), scores["chunk_top10", scope, "object"])

    tests = comparisons(scores, len(bank))
    if not tests:
        raise ValueError("No matching scope or method pairs to compare")
    out = audit.report.new_run(RUNS)
    bm25.write_csv(out / "significance_tests.csv", tests)
    bm25.write_csv(out / "complete_hits.csv", [
        dict(metric=metric, scope=scope, method=name, n=len(bank), hits=len(ids), recall=len(ids) / len(bank))
        for (metric, scope, name), ids in scores.items()
    ])
    with (out / "paired_hits.jsonl").open("x", encoding="utf-8") as handle:
        for (metric, scope, name), ids in scores.items():
            row = dict(metric=metric, scope=scope, method=name,
                       hits={qid: int(qid in ids) for qid in sorted(questions)})
            print(json.dumps(row), file=handle)
    summary = dict(release=bm25.EVAL_DIR.name, sources=sources, chunking=chunk_info, rankings=rankings,
                   n=len(bank), top_k=bm25.TOP_K, comparisons=len(tests),
                   family_sizes=Counter(t["family"] for t in tests),
                   test="Two-sided exact McNemar; Bonferroni within family", alpha=ALPHA,
                   interval="Pointwise paired question bootstrap, percentile 95%, B minus A",
                   seed=SEED, replicates=N_BOOTSTRAP)
    with (out / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(f"{len(bank)} paired questions. Tests: {dict(summary['family_sizes'])}")
    print("Output:", out)
    return out


if __name__ == "__main__":
    main()

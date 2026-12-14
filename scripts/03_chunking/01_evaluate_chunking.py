#!/usr/bin/env python3
"""Compare BM25 chunk sizes at fixed Top 10 and fixed evidence-token budgets."""

from __future__ import annotations

import argparse
import hashlib
import math
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from importlib import import_module
from importlib.metadata import version
from pathlib import Path

import numpy as np
from huggingface_hub import try_to_load_from_cache
from rank_bm25 import BM25Okapi
from tokenizers import Tokenizer


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
bm25 = import_module("04_bm25.01_evaluate_bm25")
OUTPUT_ROOT = bm25.PROJECT_ROOT / "results" / "03_chunking" / "chunking_runs"
TOP_K = bm25.TOP_K
TOKEN_BUDGETS = (2048, 4096, 8192)
TOKENIZER = "Qwen/Qwen3-Embedding-0.6B"
REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
SEPARATOR = "\n\n"


def token_costs(corpus: list[dict], path: Path | None) -> tuple[dict, int, dict]:
    """Encode each object once. Pack token IDs, including the separator between objects."""
    if path is None:
        cached = try_to_load_from_cache(TOKENIZER, "tokenizer.json", revision=REVISION)
        if not isinstance(cached, str):
            raise FileNotFoundError(f"{TOKENIZER} not cached. Pass --tokenizer-json PATH to a local tokenizer.json.")
        path = Path(cached)
    data = path.read_bytes()
    tokenizer = Tokenizer.from_buffer(data)
    tokenizer.no_truncation()
    tokenizer.no_padding()

    def count(text):
        return len(tokenizer.encode(text, add_special_tokens=False))

    costs = {row["object_id"]: count(row["text"]) for row in corpus}
    if not all(costs.values()):
        raise ValueError("A corpus object has no tokens; check the corpus and tokenizer.")
    separator = count(SEPARATOR)
    metadata = {
        "path": str(path), "sha256": hashlib.sha256(data).hexdigest(),
        "tokenizers_version": version("tokenizers"), "separator": SEPARATOR,
        "separator_tokens": separator, "add_special_tokens": False,
    }
    return costs, separator, metadata


def sorted_objects(corpus: list[dict]) -> list[dict]:
    def key(row):
        oid = row["object_id"]
        match = re.search(r"_b(\d+)$", oid)
        return row["document_id"], int(row["page"]), int(match[1]) if match else 0, oid

    return sorted(corpus, key=key)


def make_chunk(chunk_id: str, rows: list[dict], center_page: int) -> dict:
    return {
        "chunk_id": chunk_id,
        "document_id": rows[0]["document_id"],
        "report_year": rows[0]["report_year"],
        "pages": sorted({int(row["page"]) for row in rows}),
        "center_page": center_page,
        "member_object_ids": [row["object_id"] for row in rows],
        "member_count": len(rows),
        "text": "\n".join(row["text"] for row in rows),
    }


def build_object_chunks(corpus: list[dict]) -> list[dict]:
    # Preserve the frozen input order for ties, just like object-level BM25.
    return [make_chunk(row["object_id"], [row], int(row["page"])) for row in corpus]


def build_page_chunks(corpus: list[dict], window: int = 0) -> list[dict]:
    pages = defaultdict(list)
    for row in sorted_objects(corpus):
        pages[row["document_id"], int(row["page"])].append(row)

    suffix = "page_window_3" if window else "page"
    chunks = []
    for doc, center in pages:
        rows = [obj for p in range(center - window, center + window + 1)
                for obj in pages.get((doc, p), [])]
        chunks.append(make_chunk(f"{doc}_p{center:03d}_{suffix}", rows, center))
    return chunks


def build_object_window_chunks(corpus: list[dict]) -> list[dict]:
    by_doc = defaultdict(list)
    for row in sorted_objects(corpus):
        by_doc[row["document_id"]].append(row)

    chunks = []
    for doc, rows in by_doc.items():
        for start in range(0, len(rows), 6):  # Eight objects, two shared with the next window.
            window = rows[start:start + 8]
            chunks.append(make_chunk(f"{doc}_objwin_{start:05d}", window, int(window[0]["page"])))
    return chunks


BUILDERS = {
    "object": build_object_chunks,
    "page": build_page_chunks,
    "page_window_3": lambda corpus: build_page_chunks(corpus, window=1),
    "object_window_8": build_object_window_chunks,
}


def coverage(hits: list[dict], groups: list[list], field: str, document_id: str) -> tuple[int, int, list]:
    """Return first partial rank, first complete rank and the first completed group."""
    candidates = {value for group in groups for value in group}
    found = set()
    first = 0
    for rank, hit in enumerate(hits, 1):
        if hit["document_id"] != document_id:
            continue
        found.update(hit[field])
        if not first and candidates.intersection(found):
            first = rank
        for group in groups:
            if group and found.issuperset(group):
                return first, rank, group
    return first, 0, []


def score(question: dict, method: str, hits: list[dict], pages: dict, members: dict) -> dict:
    groups = question["acceptable_complete_object_id_sets"]
    # Count the first ten chunks, not the first ten objects inside those chunks.
    ranked = hits[:TOP_K]
    doc = question["document_id"]
    first, complete, matched = coverage(ranked, groups, "member_object_ids", doc)
    page_groups = [sorted({pages[oid] for oid in group}) for group in groups]
    first_page, complete_page, _ = coverage(ranked, page_groups, "pages", doc)

    # Binary chunk relevance for nDCG. An overlapping window is still one chunk.
    relevant = {cid for group in groups for oid in group for cid in members[oid]}
    dcg = sum(1 / math.log2(i + 2) for i, hit in enumerate(ranked) if hit["chunk_id"] in relevant)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(TOP_K, len(relevant))))
    return {
        **{key: question[key] for key in bm25.QUESTION_FIELDS},
        "question_type": question["question_type"], "method": method,
        "gold_evidence_object_ids": question["gold_evidence_object_ids"],
        "gold_evidence_pages": question["gold_evidence_pages"],
        "acceptable_complete_object_id_sets": groups, "top_k": ranked,
        "complete_hit_at_10": bool(matched), "matched_object_ids": matched,
        "any_rank": first, "complete_rank": complete,
        "any_page_rank": first_page, "complete_page_rank": complete_page,
        "ndcg_at_10": dcg / ideal,
    }


def ranked_objects(chunks):
    """Keep the first occurrence of each object across overlapping chunks."""
    seen = set()
    for rank, chunk in enumerate(chunks, 1):
        for oid in chunk["member_object_ids"]:
            if oid not in seen:
                seen.add(oid)
                yield oid, chunk["document_id"], rank


def budget_scores(question: dict, chunks, costs: dict[str, int], separator: int) -> dict:
    stream = ranked_objects(chunks)
    pending = next(stream, None)
    included, eligible = [], set()
    used = last_rank = 0
    results = {}
    for limit in TOKEN_BUDGETS:
        # Stop at the first non-fitting object; never skip ahead or consult gold to pack.
        while pending:
            oid, doc, rank = pending
            cost = costs[oid] + (separator if included else 0)
            if used + cost > limit:
                break
            used += cost
            last_rank = rank
            included.append(oid)
            if doc == question["document_id"]:
                eligible.add(oid)
            pending = next(stream, None)

        matched = next((group for group in question["acceptable_complete_object_id_sets"]
                        if group and eligible.issuperset(group)), [])
        results[str(limit)] = {
            "tokens_used": used, "last_chunk_rank": last_rank,
            "included_object_ids": included.copy(), "next_object_id": pending[0] if pending else None,
            "complete_hit": bool(matched), "matched_object_ids": matched,
        }
    return results


def run_bm25(chunks: list[dict], questions: list[dict], method: str, pages: dict,
             costs: dict[str, int], separator: int) -> list[dict]:
    by_year = method.endswith("_year")
    pools = defaultdict(list)
    members = defaultdict(list)
    for chunk in chunks:
        pools[chunk["document_id"] if by_year else None].append(chunk)
        for oid in chunk["member_object_ids"]:
            members[oid].append(chunk["chunk_id"])
    if members.keys() != pages.keys():
        raise ValueError(f"{method}: chunk members do not cover the frozen corpus")
    indexes = {doc: BM25Okapi([bm25.tokenize(c["text"]) for c in pool]) for doc, pool in pools.items()}

    results = []
    for question in questions:
        doc = question["document_id"] if by_year else None
        scores = indexes[doc].get_scores(bm25.tokenize(question["question"]))
        order = np.argsort(scores)[::-1]
        hits = [dict(pools[doc][idx], rank=rank, score=float(scores[idx]))
                for rank, idx in enumerate(order[:TOP_K], 1)]
        row = score(question, method, hits, pages, members)
        ranked = (pools[doc][idx] for idx in order)
        row["token_budgets"] = budget_scores(question, ranked, costs, separator)
        results.append(row)
    return results


def budget_summary(rows: list[dict]) -> list[dict]:
    totals = []
    for limit in TOKEN_BUDGETS:
        scores = [row["token_budgets"][str(limit)] for row in rows]
        hits = sum(s["complete_hit"] for s in scores)
        totals.append({
            "method": rows[0]["method"], "token_budget": limit, "n": len(scores),
            "complete_hits": hits, "complete_recall": hits / len(scores),
            "avg_tokens_used": sum(s["tokens_used"] for s in scores) / len(scores),
            "avg_objects": sum(len(s["included_object_ids"]) for s in scores) / len(scores),
        })
    return totals


def aggregate(rows: list[dict]) -> dict:
    metrics = bm25.aggregate(rows)
    for k in (1, 3, 5, TOP_K):
        for name, field in (("object", "any_rank"), ("page", "any_page_rank"),
                            ("complete", "complete_rank"), ("complete_page", "complete_page_rank")):
            metrics[f"{name}_recall_at_{k}"] = sum(0 < r[field] <= k for r in rows) / len(rows)
    for name, field in (("mrr", "any_rank"), ("complete_mrr", "complete_rank")):
        metrics[name] = sum(1 / r[field] for r in rows if r[field]) / len(rows)
    metrics["ndcg_at_10"] = sum(r["ndcg_at_10"] for r in rows) / len(rows)
    metrics["avg_top10_chars"] = sum(len(h["text"]) for r in rows for h in r["top_k"]) / len(rows)
    return metrics


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setting", choices=("both", "year", "unrestricted"), default="both")
    parser.add_argument("--strategies", nargs="+", choices=list(BUILDERS), default=list(BUILDERS))
    parser.add_argument("--tokenizer-json", type=Path, help=f"Local tokenizer.json (default: cached {TOKENIZER}).")
    args = parser.parse_args(argv)
    corpus, questions, sources = bm25.load_inputs()
    print(f"Corpus: {sources['corpus']['path']} ({len(corpus)} units)")
    print(f"Benchmark: {sources['benchmark']['path']} ({len(questions)} text questions)")
    pages = {row["object_id"]: int(row["page"]) for row in corpus}
    costs, separator, tokenizer = token_costs(corpus, args.tokenizer_json)
    print(f"Tokenizer: {tokenizer['path']} | Evidence budgets: {TOKEN_BUDGETS}")
    out = OUTPUT_ROOT / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True, exist_ok=False)
    results, settings = {}, {}
    multi, budgets = [], []
    for strategy in dict.fromkeys(args.strategies):
        chunks = BUILDERS[strategy](corpus)
        for scope, suffix in (("unrestricted", ""), ("year", "_year")):
            if args.setting not in ("both", scope):
                continue
            method = f"{strategy}_bm25{suffix}"
            print(f"{method}: {len(chunks)} chunks", flush=True)
            rows = run_bm25(chunks, questions, method, pages, costs, separator)
            bm25.write_topk(out, method, rows)
            for totals in budget_summary(rows):
                budgets.append({"strategy": strategy, "scope": scope, **totals})
                print(f"  {totals['token_budget']} tokens: {totals['complete_hits']}/{len(rows)} "
                      f"({totals['complete_recall']:.2%})")
            results[method] = rows
            settings[method] = {
                "scope": scope, "strategy": strategy, "chunks": len(chunks),
                "avg_member_objects": sum(c["member_count"] for c in chunks) / len(chunks),
                "avg_pages": sum(len(c["pages"]) for c in chunks) / len(chunks),
            }
            subset = [row for row in rows if row["question_type"] == "multi_hop_cross_section"]
            if subset:
                multi.append(aggregate(subset))

    if multi:
        bm25.write_csv(out / "chunking_multihop_metrics.csv", multi)
    bm25.write_csv(out / "chunking_token_budgets.csv", budgets)
    bm25.write_summary(
        out, "chunking", "retrieval", results, settings, sources, len(corpus),
        metrics=aggregate, setting=args.setting, release=bm25.EVAL_DIR.name,
        tokenizer=tokenizer, token_budgets=TOKEN_BUDGETS, budget_results=budgets,
        budget_rule="Evidence only. Use the full ranking, expanding chunks in member order and "
                    "keeping each object once. Concatenate separately encoded objects and separators. "
                    "Stop before the first object exceeding the budget. A hit requires one complete "
                    "accepted group from the target report. Wrong-report objects consume budget too.",
        accepted_evidence_groups=sum(len(q["acceptable_complete_object_id_sets"]) for q in questions),
        metric_notes="Top 10 chunks, union of member IDs. Object/page recall and MRR without "
                     "'complete' count any hit. Pages are diagnostic only. nDCG uses binary chunk relevance.",
    )


if __name__ == "__main__":
    main()

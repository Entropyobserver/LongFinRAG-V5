#!/usr/bin/env python3
"""Evaluate full-corpus and report-scoped BM25 on the frozen text questions."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FROZEN = PROJECT_ROOT / "results" / "02_eval_corpus" / "04_build_release"
LEGACY_FROZEN = FROZEN.with_name("frozen")
EVAL_DIR = FROZEN / "20261213_780_v5"
BENCHMARK = EVAL_DIR / "eval_questions_780.jsonl"
CORPUS = FROZEN / "20261212_v1" / "eval_corpus.jsonl"
# The paired task must never use the labeled master file as its query input.
PAIRS = FROZEN / "refusal_120" / "20261213_v3"
PAIR_COUNT = 60
QUESTION_FIELDS = ("question_id", "question", "document_id", "report_year")
OUTPUT_ROOT = PROJECT_ROOT / "results" / "04_bm25" / "bm25_runs"
EXPECTED_UNITS = 45_492
EXPECTED_COUNTS = {"mapped": 600, "page_only": 60, "paired_answerable": PAIR_COUNT, "unanswerable": PAIR_COUNT}
TOP_K = 10


def release_path(path: Path) -> Path:
    # Published manifests retain their original paths and SHA-256 hashes.
    paired = FROZEN.with_name("03_build_refusal_pairs") / "refusal_120"
    if path.is_relative_to(paired):
        return FROZEN / "refusal_120" / path.relative_to(paired)
    for alias in (LEGACY_FROZEN, FROZEN.with_name("benchmark_release")):
        if path.is_relative_to(alias):
            return FROZEN / path.relative_to(alias)
    return path


def verify_frozen_file(path: Path, sha256: str) -> None:
    path = release_path(path)
    if not path.is_relative_to(FROZEN):
        return
    files = json.loads((EVAL_DIR / "manifest.json").read_text(encoding="utf-8"))["files"]
    if not any(release_path(PROJECT_ROOT / f["path"]) == path and f["sha256"] == sha256 for f in files.values()):
        raise ValueError(f"File does not match {EVAL_DIR.name}: {path}")


def load_jsonl(path: Path) -> tuple[list[dict], dict]:
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    verify_frozen_file(path, digest)
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    return rows, {"path": str(path), "sha256": digest}


def add_task(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--task", choices=("retrieval", "refusal"), default="retrieval",
                        help=f"{EXPECTED_COUNTS['mapped']} text questions (default) or the {2 * PAIR_COUNT} blind paired questions.")


def run_root(root: Path, task: str) -> Path:
    return root.with_name("refusal_runs") if task == "refusal" else root


def latest(root: Path, summary: str) -> Path:
    completed = sorted(root.glob(f"*/{summary}"))
    if not completed:
        raise FileNotFoundError(f"No completed {summary} in {root}")
    return completed[-1].parent


def load_locked(name: str) -> tuple[list[dict], dict]:
    rows, source = load_jsonl(PAIRS / name)
    lock = json.loads((PAIRS / "lock.json").read_text(encoding="utf-8"))
    if source["sha256"] != lock["files"][name] or len(rows) != 2 * PAIR_COUNT:
        raise ValueError(f"Different or incomplete paired benchmark: {name}")
    return rows, source


def blind_questions() -> tuple[list[dict], dict]:
    rows, source = load_locked("questions_120.jsonl")
    if any(row.keys() != set(QUESTION_FIELDS) or not row["question"].strip() for row in rows):
        raise ValueError("Expected only the blind question fields")
    if len({q["question_id"] for q in rows if q["question_id"]}) != len(rows):
        raise ValueError("Empty or duplicate question_id")
    return rows, source


def load_inputs(task: str = "retrieval") -> tuple[list[dict], list[dict], dict]:
    corpus, source = load_jsonl(CORPUS)
    if len(corpus) != EXPECTED_UNITS:
        raise ValueError(f"Unexpected inputs: {len(corpus)} units")
    documents = {row["object_id"]: row["document_id"] for row in corpus}
    if len(documents) != len(corpus) or not all(documents):
        raise ValueError("Empty or duplicate object_id")
    if task == "refusal":
        questions, bank = blind_questions()
        reports = Counter((u["document_id"], u["report_year"]) for u in corpus)
        for q in questions:
            if reports[q["document_id"], q["report_year"]] < TOP_K:
                raise ValueError(f"{q['question_id']}: missing report or too few units")
        return corpus, questions, {"corpus": source, "benchmark": bank}

    benchmark, bank = load_jsonl(BENCHMARK)
    counts = Counter(row["evidence_mapping_status"] for row in benchmark)
    if counts != EXPECTED_COUNTS:
        raise ValueError(f"Unexpected inputs: {dict(counts)} questions")
    qids = {row["question_id"] for row in benchmark}
    if len(qids) != len(benchmark) or not all(qids):
        raise ValueError("Empty or duplicate question_id")

    questions = [row for row in benchmark if row["evidence_mapping_status"] == "mapped"]
    for row in questions:
        qid = row["question_id"]
        if not row["is_answerable"] or not row["object_scoring_eligible"]:
            raise ValueError(f"{qid}: not eligible for text scoring")
        groups = row["acceptable_complete_object_id_sets"]
        if not groups or groups[0] != row["gold_evidence_object_ids"]:
            raise ValueError(f"{qid}: missing or inconsistent primary evidence")
        for group in groups:
            if not isinstance(group, list) or not group or len(set(group)) != len(group):
                raise ValueError(f"{qid}: invalid evidence group {group!r}")
            for oid in group:
                if oid not in documents or documents[oid] != row["document_id"]:
                    raise ValueError(f"{qid}: missing or wrong-report evidence {oid}")
    return corpus, questions, {"corpus": source, "benchmark": bank}


def tokenize(text: str) -> list[str]:
    text = re.sub(r"[^\w\s]", " ", text.lower())
    return [token for token in text.split() if len(token) > 2]


def matched_group(groups: list[list[str]], hits: list[dict]) -> list[str]:
    retrieved = {hit["object_id"] for hit in hits[:TOP_K]}
    return next((group for group in groups if group and set(group) <= retrieved), [])


def scored_row(question: dict, method: str, hits: list[dict], task: str = "retrieval") -> dict:
    row = {key: question[key] for key in QUESTION_FIELDS}
    row.update(method=method, top_k=hits)
    if task == "refusal":
        return row
    groups = question["acceptable_complete_object_id_sets"]
    matched = matched_group(groups, hits)
    return dict(row, question_type=question["question_type"],
                gold_evidence_object_ids=question["gold_evidence_object_ids"],
                gold_evidence_pages=question["gold_evidence_pages"],
                acceptable_complete_object_id_sets=groups,
                complete_hit_at_10=bool(matched), matched_object_ids=matched)


def run_bm25(corpus: list[dict], questions: list[dict], method: str, task: str = "retrieval") -> list[dict]:
    import numpy as np
    from rank_bm25 import BM25Okapi

    # Keep one index for global search, or one per report for BM25-year.
    pools = defaultdict(list)
    for row in corpus:
        key = row["document_id"] if method == "bm25_year" else None
        pools[key].append(row)
    indexes = {key: BM25Okapi([tokenize(row["text"]) for row in pool]) for key, pool in pools.items()}

    results = []
    for question in questions:
        key = question["document_id"] if method == "bm25_year" else None
        scores = indexes[key].get_scores(tokenize(question["question"]))
        top_k = []
        for rank, idx in enumerate(np.argsort(scores)[::-1][:TOP_K], start=1):
            item = pools[key][idx]
            top_k.append({
                "rank": rank, "score": float(scores[idx]), "object_id": item["object_id"],
                "document_id": item["document_id"], "report_year": item["report_year"],
                "page": item["page"], "object_type": item.get("object_type"),
                "page_type": item.get("page_type"), "text": item["text"],
            })

        results.append(scored_row(question, method, top_k, task))
    return results


def aggregate(results: list[dict]) -> dict:
    hits = sum(row["complete_hit_at_10"] for row in results)
    return {
        "method": results[0]["method"], "n": len(results),
        "complete_hits_at_10": hits, "complete_recall_at_10": hits / len(results),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_topk(out: Path, method: str, rows: list[dict]) -> None:
    with (out / f"{method}_topk.jsonl").open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_summary(out: Path, name: str, task: str, results: dict, settings: dict,
                  sources: dict, corpus_size: int, *, metrics=aggregate, **metadata) -> None:
    sample = next(iter(results.values()))
    summary = {
        "task": task, "sources": sources, "corpus_units": corpus_size, "text_questions": len(sample),
        "top_k": TOP_K, "settings": settings, **metadata,
    }
    if task == "refusal":
        summary["evaluation_rule"] = "Blind rankings only. Score responses after generation."
        print(f"{len(sample)} blind questions per method; no object recall.")
    else:
        overall, by_type = [], []
        for method, rows in results.items():
            score = metrics(rows)
            overall.append(score)
            groups = defaultdict(list)
            for row in rows:
                groups[row["question_type"]].append(row)
            for kind, group in sorted(groups.items()):
                by_type.append({"question_type": kind, **metrics(group)})
            print(f"{method} complete@10: {score['complete_hits_at_10']}/{len(rows)} "
                  f"({score['complete_recall_at_10']:.2%})")
        write_csv(out / f"{name}_overall.csv", overall)
        write_csv(out / f"{name}_by_type.csv", by_type)
        multihop = [row for row in by_type if row["question_type"] == "multi_hop_cross_section"]
        if name == "dense" and multihop:
            write_csv(out / "dense_multihop_metrics.csv", multihop)
        summary.update(overall=overall, question_type_counts=dict(Counter(q["question_type"] for q in sample)),
                       evaluation_rule="Top 10 must contain all object IDs from at least one accepted group.")

    # Only a completed run has a summary.
    with (out / f"{name}_summary.json").open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    print(f"Output: {out}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_task(parser)
    task = parser.parse_args(argv).task
    corpus, questions, sources = load_inputs(task)
    print(f"Corpus: {CORPUS} ({len(corpus)} units)")
    print(f"Benchmark: {sources['benchmark']['path']} ({len(questions)} questions)")
    out = run_root(OUTPUT_ROOT, task) / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True, exist_ok=False)
    results = {}
    settings = {"bm25": {"scope": "global"}, "bm25_year": {"scope": "report"}}
    for method in settings:
        results[method] = run_bm25(corpus, questions, method, task)
        write_topk(out, method, results[method])
    write_summary(out, "bm25", task, results, settings, sources, len(corpus))


if __name__ == "__main__":
    main()

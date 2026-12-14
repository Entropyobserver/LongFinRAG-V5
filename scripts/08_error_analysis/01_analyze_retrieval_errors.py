"""Audit V5 object rankings offline. No PDF, embedding model or retrieval call."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from importlib import import_module
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
report = import_module("05_dense.02_collect_dense_results")
bm25 = report.bm25
RESULTS = bm25.PROJECT_ROOT / "results"
RUNS = RESULTS / "08_error_analysis/analysis_runs"
ROOTS = {
    "bm25": bm25.OUTPUT_ROOT,
    "dense": report.RUNS,
    "hybrid": RESULTS / "06_hybrid/hybrid_runs",
    "hybrid_unrestricted": RESULTS / "06_hybrid/hybrid_runs",
    "reranker": RESULTS / "07_reranker/reranker_runs",
    "chunking": RESULTS / "03_chunking/chunking_runs",
}
CATEGORIES = ("complete", "partial", "same_page_wrong_object", "adjacent_page",
              "same_report_wrong_page", "wrong_report")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def classify(question, hits, units):
    groups = question["acceptable_complete_object_id_sets"]
    retrieved = {h["object_id"] for h in hits}
    # Reference-only PDF pages are never gold text pages.
    gold = {oid for group in groups for oid in group}
    pages = {units[oid]["page"] for oid in gold}
    same_doc = {h["page"] for h in hits if h["document_id"] == question["document_id"]}
    matched = bm25.matched_group(groups, hits)
    if matched:
        status = "complete"
    elif retrieved & gold:
        status = "partial"
    elif same_doc & pages:
        status = "same_page_wrong_object"
    elif any(abs(p - target) == 1 for p in same_doc for target in pages):
        status = "adjacent_page"
    elif same_doc:
        status = "same_report_wrong_page"
    else:
        status = "wrong_report"
    return dict(status=status, text_pages=sorted(pages), matched_group=matched,
                found_ids=sorted(retrieved & gold),
                missing_by_group=[[oid for oid in group if oid not in retrieved] for group in groups],
                top10_ids=[h["object_id"] for h in hits],
                top10_locations=[[h["document_id"], h["page"]] for h in hits])


def discover(*, include_chunking=True):
    # Pelle writes separate runs per model. Resolve the latest per method, not per folder.
    paths = {}
    for kind, root in ROOTS.items():
        if kind == "chunking" and (not include_chunking or ("bm25" in paths and "bm25_year" in paths)):
            continue
        for manifest in sorted(root.glob(f"*/{kind}_summary.json"), reverse=True):
            for method, cfg in json.loads(manifest.read_bytes())["settings"].items():
                key = method
                if kind == "chunking":
                    if cfg["strategy"] != "object":
                        continue
                    key = method.removeprefix("object_")
                paths.setdefault(key, manifest.parent / f"{method}_topk.jsonl")
    if not paths and include_chunking:
        raise FileNotFoundError("No completed V5 rankings. Run BM25 or pass --inputs.")
    return list(paths.values())


def analyze(path, questions, units, sources):
    method = path.name.removesuffix("_topk.jsonl")
    tags = [t for t in ROOTS if (path.parent / f"{t}_summary.json").is_file()]
    if len(tags) != 1 or path.name != method + "_topk.jsonl":
        raise ValueError(f"Expected a ranking with one completed run manifest: {path}")
    tag = tags[0]
    meta = report.check_run(path.parent, tag, "retrieval", sources, len(questions))
    if meta["corpus_units"] != len(units) or method not in meta["settings"]:
        raise ValueError(f"Wrong corpus size or unknown method: {path}")
    cfg = meta["settings"][method]
    scope = cfg["scope"]
    if tag == "chunking":
        if cfg["strategy"] != "object" or cfg["chunks"] != len(units):
            raise ValueError(f"Only single-object BM25 rankings are comparable: {path}")
        scope = {"unrestricted": "global", "year": "report"}.get(scope)
    if scope not in ("global", "report"):
        raise ValueError(f"Invalid scope: {path}")
    digest = sha(path)
    ranked = report.rescore(path, method, scope, questions, units, object_chunks=tag == "chunking")
    if sha(path) != digest or cfg.get("union_sha256", digest) != digest:
        raise ValueError(f"Ranking changed: {path}")
    rows = []
    for row in ranked:
        qid = row["question_id"]
        details = classify(questions[qid], row["top_k"], units)
        rows.append(dict(method=method, scope=scope, question_id=qid, document_id=row["document_id"],
                         question_type=row["question_type"], **details))
    expected = [s for s in meta["overall"] if s["method"] == method]
    hits = sum(r["status"] == "complete" for r in rows)
    if len(expected) != 1 or expected[0]["n"] != len(rows) or expected[0]["complete_hits_at_10"] != hits:
        raise ValueError(f"Complete@10 differs from original run: {path}")
    return rows, dict(method=method, scope=scope, path=str(path.resolve()), sha256=digest,
                      manifest_sha256=sha(path.parent / f"{tag}_summary.json"))


def counts(rows):
    freq = Counter(r["status"] for r in rows)
    return dict(method=rows[0]["method"], scope=rows[0]["scope"], n=len(rows),
                complete_recall_at_10=freq["complete"] / len(rows),
                **{name: freq[name] for name in CATEGORIES})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", type=Path, help="Explicit V5 *_topk.jsonl files")
    args = parser.parse_args(argv)
    paths = args.inputs or discover()
    corpus, bank, sources = bm25.load_inputs()
    units = {u["object_id"]: u for u in corpus}
    questions = {q["question_id"]: q for q in bank}
    rankings, overall, typed, details = {}, [], [], []
    for path in paths:
        rows, source = analyze(path, questions, units, sources)
        method = source["method"]
        if method in rankings:
            raise ValueError(f"Duplicate method: {method}")
        rankings[method] = source
        details.extend(rows)
        totals = counts(rows)
        overall.append(totals)
        groups = defaultdict(list)
        for row in rows:
            groups[row["question_type"]].append(row)
        typed.extend(dict(question_type=t, **counts(group)) for t, group in sorted(groups.items()))
        print(f"{method}: {totals['complete']}/{len(rows)} complete, {totals['partial']} partial")
    out = report.new_run(RUNS)
    analysis = out / "by_question.jsonl"
    with analysis.open("x", encoding="utf-8", newline="\n") as handle:
        for row in details:
            print(json.dumps(row, ensure_ascii=False), file=handle)
    bm25.write_csv(out / "overall.csv", overall)
    bm25.write_csv(out / "by_question_type.csv", typed)
    summary = dict(sources=sources, rankings=rankings, top_k=bm25.TOP_K, text_questions=len(bank),
                   analysis_sha256=sha(analysis), overall=overall)
    with (out / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print("Output:", out)
    return out


if __name__ == "__main__":
    main()

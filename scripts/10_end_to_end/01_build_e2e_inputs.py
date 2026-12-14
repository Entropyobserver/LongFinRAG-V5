#!/usr/bin/env python3
"""Build versioned E2E inputs, or audit marked evidence offline without ranking."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
report = import_module("05_dense.02_collect_dense_results")
bm25 = report.bm25
OUTPUT_ROOT = PROJECT_ROOT / "results" / "10_end_to_end" / "qa" / "input_runs"
REFUSAL_ROOT = OUTPUT_ROOT.with_name("refusal_runs")
PROMPT_VERSION = "e2e_qa_v3"


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def index_by(rows: list[dict], field: str) -> dict[str, dict]:
    index = {}
    for row in rows:
        key = row[field]
        if not isinstance(key, str) or not key or key in index:
            raise ValueError(f"Empty or duplicate {field}: {key!r}")
        index[key] = row
    return index


def evidence_from_ids(object_ids: list[str], corpus: dict[str, dict], source: str) -> list[dict]:
    evidence = []
    seen = set()
    for rank, oid in enumerate(object_ids, start=1):
        if oid in seen or oid not in corpus:
            raise ValueError(f"{source}: duplicate or unknown evidence object {oid!r}")
        seen.add(oid)
        unit = corpus[oid]
        text = " ".join(unit["text"].split())
        if not text:
            raise ValueError(f"{source}: empty corpus text for {oid}")
        evidence.append({
            "rank": rank, "source": source, "object_id": oid,
            "document_id": unit["document_id"], "page": unit["page"],
            "object_type": unit.get("object_type"), "text": text,
        })
    return evidence


def evidence_from_retrieval(question: dict, ranked: dict, corpus: dict[str, dict], setting: str) -> list[dict]:
    qid = question["question_id"]
    for key in ("question_id", "question", "document_id", "question_type", "report_year",
                "gold_evidence_object_ids", "gold_evidence_pages"):
        if key in ranked and ranked[key] != question.get(key):
            raise ValueError(f"{qid}: {setting} was built with different {key}")
    hits = ranked["top_k"]
    rows = evidence_from_ids([hit["object_id"] for hit in hits], corpus, setting)
    for hit, unit in zip(hits, rows, strict=True):
        for key in ("document_id", "page"):
            if key in hit and hit[key] != unit[key]:
                raise ValueError(f"{qid}: {setting} {key} mismatch for {unit['object_id']}")
    return rows


def render_block(ev: dict) -> str:
    return f"[{ev['rank']}] {ev['document_id']}, page {ev['page']}, {ev['object_type']}: {ev['text']}"


def pack_evidence(evidence: list[dict], max_chars: int, top_k: int | None = None) -> dict:
    provided, omitted, blocks = [], [], []
    used = 0
    for ev in evidence:
        block = render_block(ev)
        size = len(block) + (2 if blocks else 0)
        if top_k is not None and ev["rank"] > top_k:
            reason = "rank_limit"
        elif used + size > max_chars:
            reason = "character_budget"
        else:
            provided.append(ev)
            blocks.append(block)
            used += size
            continue
        omitted.append({key: ev[key] for key in ("rank", "object_id", "document_id", "page")} | {
            "reason": reason, "block_chars": len(block),
        })
    return {
        "provided_evidence": provided,
        "omitted_evidence": omitted,
        "evidence_context": "\n\n".join(blocks) if blocks else "No evidence provided.",
        "evidence_chars": used,
        "all_candidates_included": not omitted,
    }


def build_prompt(setting: str, question: str, evidence_context: str) -> tuple[str, str]:
    if setting == "closed_book":
        return "You are a careful financial question-answering system.", (
            "Answer the question from your internal knowledge without retrieved evidence.\n"
            "If you cannot answer reliably, answer exactly: Insufficient evidence.\n"
            "Return only a concise final answer.\n\n"
            f"Question:\n{question}\n\nAnswer:"
        )
    return "You are a careful financial-document QA system. Use only the supplied evidence.", (
        "Answer the question using only the provided evidence.\n"
        "If the evidence is insufficient, answer exactly: Insufficient evidence.\n"
        "Return only a concise final answer.\n"
        "When answering, cite the supporting evidence using square brackets, for example [1].\n\n"
        "Cite only evidence that directly supports the answer; do not cite merely related evidence.\n\n"
        f"Question:\n{question}\n\nEvidence:\n{evidence_context}\n\nAnswer:"
    )


def select_sample(rows: list[dict], per_type: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    groups = defaultdict(list)
    for row in rows:
        groups[row["question_type"]].append(row)
    sample = []
    for question_type in sorted(groups):
        group = sorted(groups[question_type], key=lambda row: row["question_id"])
        rng.shuffle(group)
        sample.extend(sorted(group[:per_type], key=lambda row: row["question_id"]))
    return sample


def oracle_packs(row: dict, corpus: dict[str, dict], max_chars: int) -> list[dict]:
    groups = row["acceptable_complete_object_id_sets"]
    if not groups or groups[0] != row["gold_evidence_object_ids"] or any(not group for group in groups):
        raise ValueError(f"{row['question_id']}: missing or invalid accepted evidence groups")
    packs = []
    for group in groups:
        evidence = evidence_from_ids(group, corpus, "oracle")
        if any(ev["document_id"] != row["document_id"] for ev in evidence):
            raise ValueError(f"{row['question_id']}: marked evidence belongs to a different report")
        packs.append(pack_evidence(evidence, max_chars))
    return packs


def audit_oracle(questions: list[dict], corpus: dict[str, dict], max_chars: int) -> list[dict]:
    rows = []
    for row in questions:
        if row["evidence_mapping_status"] != "mapped":
            continue
        groups = []
        for ids, packed in zip(row["acceptable_complete_object_id_sets"], oracle_packs(row, corpus, max_chars), strict=True):
            groups.append({
                "required_object_ids": ids,
                "included_object_ids": [ev["object_id"] for ev in packed["provided_evidence"]],
                "omitted_evidence": packed["omitted_evidence"],
                "evidence_chars": packed["evidence_chars"],
                "complete": packed["all_candidates_included"],
            })
        rows.append({"question_id": row["question_id"], "complete": any(g["complete"] for g in groups), "groups": groups})
    if not rows:
        raise ValueError("No text questions to audit")
    return rows


def prepare_question(row: dict, corpus: dict[str, dict], rankings: dict, max_chars: int, top_k: int | None) -> list[dict]:
    qid = row["question_id"]
    if row.get("pair_id"):
        raise ValueError(f"{qid}: use --task refusal for blind paired evaluation")
    if row["evidence_mapping_status"] == "page_only":
        raise ValueError(f"{qid}: PDF-only questions need a separate evaluation")
    packed_by_setting = {"closed_book": pack_evidence([], max_chars)}
    for setting, by_qid in rankings.items():
        if qid not in by_qid:
            raise ValueError(f"{qid}: missing retrieval row for {setting}")
        packed_by_setting[setting] = pack_evidence(evidence_from_retrieval(row, by_qid[qid], corpus, setting), max_chars, top_k)
    if row["evidence_mapping_status"] == "mapped":
        candidates = oracle_packs(row, corpus, max_chars)
        picked = next((p for p in candidates if p["all_candidates_included"]), None)
        if picked is None:
            raise ValueError(f"{qid}: no complete marked evidence group fits ({max_chars} characters); run --audit-oracle")
        packed_by_setting["oracle_evidence"] = picked
    else:
        packed_by_setting["oracle_evidence"] = pack_evidence([], max_chars)

    outputs = []
    for setting, packed in packed_by_setting.items():
        system, prompt = build_prompt(setting, row["question"], packed["evidence_context"])
        outputs.append({
            "input_id": f"{qid}::{setting}", "question_id": qid, "setting": setting,
            "question_type": row["question_type"], "report_year": row["report_year"],
            "is_answerable": row["is_answerable"], "question": row["question"], "gold_answer": row["answer"],
            "gold_evidence_object_ids": row["gold_evidence_object_ids"],
            "gold_evidence_pages": row["gold_evidence_pages"],
            "prompt_version": PROMPT_VERSION, "system_prompt": system, "prompt": prompt, **packed,
        })
    return outputs


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def refusal_rankings(args, sources: dict, questions: dict, units: dict) -> tuple[dict, dict]:
    roots = {"bm25": bm25.OUTPUT_ROOT, "dense": report.RUNS,
             "hybrid": PROJECT_ROOT / "results" / "06_hybrid" / "hybrid_runs",
             "reranker": PROJECT_ROOT / "results" / "07_reranker" / "reranker_runs"}
    explicit = {name: getattr(args, f"{name}_results") for name in roots}
    names = args.retrievers or [name for name, path in explicit.items() if path] or ["bm25"]
    rankings, files = {}, {}
    for name in names:
        path = explicit[name]
        # By default select report-scoped runs. An explicit file can select global retrieval.
        root = bm25.run_root(roots[name], "refusal")
        run = path.parent if path else bm25.latest(root, f"{name}_summary.json")
        tag = name
        if name == "hybrid" and (run / "hybrid_unrestricted_summary.json").is_file():
            tag = "hybrid_unrestricted"
        manifest = report.check_run(run, tag, "refusal", sources, len(questions))
        found = False
        for method, config in manifest["settings"].items():
            file = run / f"{method}_topk.jsonl"
            scope = config["scope"]
            if (path and file != path) or (not path and scope != "report"):
                continue
            if method in rankings:
                raise ValueError(f"Duplicate retrieval method: {method}")
            rows = report.rescore(file, method, scope, questions, units, "refusal")
            rankings[method] = index_by(rows, "question_id")
            files[method] = {"path": str(file.resolve()), "sha256": digest(file), "scope": scope}
            found = True
        if not found:
            raise ValueError(f"No matching {name} ranking in {run}")
    return rankings, files


def build_refusal_inputs(args) -> tuple[list[dict], dict]:
    corpus, questions, sources = bm25.load_inputs("refusal")
    units = index_by(corpus, "object_id")
    rankings, files = refusal_rankings(args, sources, index_by(questions, "question_id"), units)
    rows = []
    for q in questions:
        qid = q["question_id"]
        for method, by_id in rankings.items():
            evidence = evidence_from_retrieval(q, by_id[qid], units, method)
            packed = pack_evidence(evidence, args.max_evidence_chars, args.top_k)
            system, prompt = build_prompt(method, q["question"], packed["evidence_context"])
            rows.append({
                **q, "task": "refusal", "input_id": f"{qid}::{method}", "setting": method,
                "system_prompt": system + f" Use only evidence from {q['document_id']}.",
                "prompt_version": "blind_pairs_v1", "prompt": prompt, **packed,
            })
    return rows, {
        "task": "refusal", "sources": sources, "rankings": files, "sample_questions": len(questions),
        "settings": list(rankings), "input_rows": len(rows), "top_k": args.top_k or bm25.TOP_K,
        "evidence_budget_chars": args.max_evidence_chars,
        "rows_with_omitted_evidence": sum(bool(r["omitted_evidence"]) for r in rows),
    }


def read_blind_inputs(path: Path | None) -> tuple[Path, list[dict]]:
    if path is None:
        path = bm25.latest(REFUSAL_ROOT, "summary.json") / "e2e_inputs.jsonl"
    summary = json.loads((path.parent / "summary.json").read_text(encoding="utf-8"))
    if summary.get("task") != "refusal" or digest(path) != summary["outputs"]["e2e_inputs.jsonl"]:
        raise ValueError("Wrong task or changed blind inputs")
    questions, source = bm25.blind_questions()
    if source["sha256"] != summary["sources"]["benchmark"]["sha256"]:
        raise ValueError("Different blind question version")
    rows = load_jsonl(path)
    expected = {f"{q['question_id']}::{s}": (q, s) for q in questions for s in summary["settings"]}
    if not expected or index_by(rows, "input_id").keys() != expected.keys():
        raise ValueError("Incomplete paired inputs")
    for row in rows:
        question, setting = expected[row["input_id"]]
        if row["setting"] != setting or any(row[k] != v for k, v in question.items()):
            raise ValueError(f"Changed question or method: {row['input_id']}")
    return path, rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    bm25.add_task(parser)
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--bm25-results", type=Path)
    parser.add_argument("--dense-results", type=Path)
    parser.add_argument("--hybrid-results", type=Path)
    parser.add_argument("--reranker-results", type=Path)
    parser.add_argument("--retrievers", choices=["bm25", "dense", "hybrid", "reranker"], nargs="+",
                        help="Refusal: latest report-scoped rankings (default: bm25 only).")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--audit-oracle", action="store_true", help="Check all marked text evidence groups; do not build QA prompts.")
    parser.add_argument("--all", action="store_true", help="Use all mapped text questions.")
    parser.add_argument("--per-type", type=int, help="Optional stratified sample for retrieval only.")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--top-k", type=int, help="Optional shared cap for actual retrieved hits, not for oracle evidence.")
    parser.add_argument("--max-evidence-chars", type=int, default=10_000,
                        help="Shared evidence character budget (default: %(default)s).")
    args = parser.parse_args()
    if any(n is not None and n <= 0 for n in (args.per_type, args.max_evidence_chars, args.top_k)):
        parser.error("--per-type, --top-k and --max-evidence-chars must be positive")
    if args.task == "refusal":
        if args.top_k and args.top_k > bm25.TOP_K:
            parser.error(f"Rankings contain only {bm25.TOP_K} hits per question")
        if args.benchmark or args.corpus or args.audit_oracle or args.per_type:
            parser.error("refusal uses all locked blind questions, the frozen corpus and no oracle")
        if args.retrievers and (args.bm25_results or args.dense_results or args.hybrid_results or args.reranker_results):
            parser.error("Choose --retrievers or explicit ranking files, not both")
        return args
    if args.retrievers:
        parser.error("--retrievers requires --task refusal")
    args.benchmark = args.benchmark or bm25.BENCHMARK
    args.corpus = args.corpus or bm25.CORPUS
    args.all = args.all or args.per_type is None
    if not args.audit_oracle and not (args.bm25_results and args.hybrid_results):
        parser.error("QA inputs require both --bm25-results and --hybrid-results")
    return args


def build_retrieval_inputs(args) -> tuple[dict, dict]:
    sources = {"benchmark": args.benchmark, "corpus": args.corpus}
    if not args.audit_oracle:
        sources.update(bm25_year_rag=args.bm25_results, hybrid_rag=args.hybrid_results)
        if args.reranker_results:
            sources["reranker_rag"] = args.reranker_results
        if args.dense_results:
            sources["dense_rag"] = args.dense_results
    hashes = {key: digest(path) for key, path in sources.items()}
    for key, path in (("benchmark", bm25.BENCHMARK), ("corpus", bm25.CORPUS)):
        if sources[key] == path:
            bm25.verify_frozen_file(path, hashes[key])
    questions = list(index_by(load_jsonl(args.benchmark), "question_id").values())
    corpus = index_by(load_jsonl(args.corpus), "object_id")
    modes = Counter(row["evidence_mapping_status"] for row in questions)
    if set(modes) - {"mapped", "page_only", "paired_answerable", "unanswerable"}:
        raise ValueError(f"Unknown scoring mode: {modes}")

    summary = {
        "mode": "oracle_audit" if args.audit_oracle else "qa_inputs",
        "benchmark_counts": dict(modes), "evidence_budget_chars": args.max_evidence_chars,
        "sources": {key: {"path": str(path.resolve()), "sha256": hashes[key]} for key, path in sources.items()},
    }
    if args.audit_oracle:
        rows = audit_oracle(questions, corpus, args.max_evidence_chars)
        summary.update(text_questions=len(rows), complete_questions=sum(row["complete"] for row in rows),
                       incomplete_questions=[row["question_id"] for row in rows if not row["complete"]],
                       evidence_groups=sum(len(row["groups"]) for row in rows),
                       complete_groups=sum(g["complete"] for row in rows for g in row["groups"]))
        files = {"oracle_evidence_audit.jsonl": rows}
    else:
        eligible = [row for row in questions if row["evidence_mapping_status"] == "mapped"]
        if args.reranker_results:
            path = args.reranker_results.resolve()
            refs = {k: {"sha256": hashes[k]} for k in ("benchmark", "corpus")}
            manifest = report.check_run(path.parent, "reranker", "retrieval", refs, len(eligible))
            method = path.name.removesuffix("_topk.jsonl")
            config = manifest["settings"][method]
            report.rescore(path, method, config["scope"], index_by(eligible, "question_id"), corpus)
        sample = eligible if args.all else select_sample(eligible, args.per_type, args.seed)
        rankings = {key: index_by(load_jsonl(path), "question_id") for key, path in sources.items() if key.endswith("_rag")}
        rows = [item for row in sample for item in prepare_question(row, corpus, rankings, args.max_evidence_chars, args.top_k)]
        summary.update(sample_questions=len(sample), input_rows=len(rows), top_k=args.top_k,
                       sampling="all" if args.all else "stratified", seed=args.seed,
                       per_type=None if args.all else args.per_type, excluded_pdf_only=modes["page_only"],
                       rows_with_omitted_evidence=sum(bool(row["omitted_evidence"]) for row in rows))
        files = {f"e2e_sample_{len(sample)}.jsonl": sample, "e2e_inputs.jsonl": rows}
    if any(digest(path) != hashes[key] for key, path in sources.items()):
        raise ValueError("Input changed while being read")

    return files, summary


def main() -> None:
    args = parse_args()
    if args.task == "refusal":
        rows, summary = build_refusal_inputs(args)
        files = {"e2e_inputs.jsonl": rows}
        root = REFUSAL_ROOT
    else:
        files, summary = build_retrieval_inputs(args)
        root = OUTPUT_ROOT
    out = (args.output_root or root) / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True, exist_ok=False)
    for name, items in files.items():
        write_jsonl(out / name, items)
    summary["outputs"] = {name: digest(out / name) for name in files}
    with (out / "summary.json").open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(out.resolve())
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Evaluate full-corpus and report-scoped dense retrieval on the BM25 text set."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from packaging.version import Version


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
report = import_module("05_dense.02_collect_dense_results")
DEFAULT_MODELS = ["intfloat/e5-large-v2", "BAAI/bge-m3", "Qwen/Qwen3-Embedding-0.6B"]
CACHE = report.ROOT / "cache" / "versioned"
INSTRUCTION = "Instruct: Given a question about annual reports, retrieve the relevant passage that answers the question.\nQuery: "


def safe_name(model_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "__", model_name)


def check_model_support(names: list[str]) -> None:
    if not any("nemotron-3-embed" in name.lower() for name in names):
        return
    for package, minimum in (("transformers", "5.2.0"), ("sentence-transformers", "5.4.1")):
        installed = version(package)
        if Version(installed) < Version(minimum):
            raise RuntimeError(f"Nemotron: need {package}>={minimum}, found {installed}.")


def load_model(name: str, args: argparse.Namespace):
    from sentence_transformers import SentenceTransformer

    options = {}
    if args.precision != "fp32":
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Half precision requires a CUDA device.")
        if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("This GPU does not support BF16.")
        # Load directly in the target dtype: the 27B FP32 weights won't fit on one H100.
        dtype_key = "dtype" if Version(version("transformers")) >= Version("4.56") else "torch_dtype"
        options["model_kwargs"] = {dtype_key: torch.bfloat16 if args.precision == "bf16" else torch.float16}
        options["device"] = "cuda"
    if "nemotron-3-embed" in name.lower():
        options.setdefault("model_kwargs", {})["attn_implementation"] = "sdpa"
        options["processor_kwargs"] = {"padding_side": "left"}
    model = SentenceTransformer(name, revision=args.revision, local_files_only=args.offline, **options)
    if args.max_seq_length is not None:
        model.max_seq_length = args.max_seq_length
    return model


def prefixes(name: str) -> tuple[str, str]:
    """Return document and query prefixes, in that order."""
    name = name.lower()
    if "e5" in name or "nemotron-3-embed" in name:
        return "passage: ", "query: "
    if "qwen3-embedding" in name or "harrier-oss" in name:
        return "", INSTRUCTION
    return "", ""


def encode(model, texts: list[str], batch_size: int, **kwargs) -> np.ndarray:
    vectors = model.encode(
        texts, batch_size=batch_size, normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=True, **kwargs,
    )
    return np.asarray(vectors, dtype=np.float32)


def encode_corpus(model, corpus: list[dict], config: dict, sha256: str, batch_size: int) -> np.ndarray:
    # A new corpus or encoding configuration must never replace an older cache.
    key = json.dumps([sha256, config], sort_keys=True).encode()
    cache = CACHE / (hashlib.sha256(key).hexdigest() + ".npy")
    if cache.is_file():
        return np.load(cache, allow_pickle=False)

    prefix = config["passage_prefix"]
    vectors = encode(model, [prefix + row["text"] for row in corpus], batch_size)
    if vectors.ndim != 2 or len(vectors) != len(corpus) or not np.isfinite(vectors).all():
        raise ValueError("Invalid corpus vectors; not caching")
    CACHE.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=CACHE) as tmp:
        staged = Path(tmp) / cache.name
        np.save(staged, vectors)
        if not cache.exists():
            staged.rename(cache)
    return vectors


def encode_questions(model, name: str, questions: list[dict], batch_size: int) -> np.ndarray:
    _, prefix = prefixes(name)
    texts = [prefix + q["question"] for q in questions]
    if "snowflake-arctic-embed" in name.lower():
        return encode(model, texts, batch_size, prompt_name="query")
    return encode(model, texts, batch_size)


def similarity_scores(name: str, corpus: list[dict], questions: list[dict],
                      corpus_hash: str, args: argparse.Namespace) -> tuple[np.ndarray, dict]:
    model = load_model(name, args)
    passage_prefix, query_prefix = prefixes(name)
    config = {
        "model": name, "max_seq_length": model.max_seq_length,
        "revision": args.revision, "precision": args.precision,
        "passage_prefix": passage_prefix, "query_prefix": query_prefix,
    }
    passages = encode_corpus(model, corpus, config, corpus_hash, args.batch_size)
    queries = encode_questions(model, name, questions, args.batch_size)
    scores = queries @ passages.T
    if scores.shape != (len(questions), len(corpus)) or not np.isfinite(scores).all():
        raise ValueError(f"{name}: invalid similarity scores")
    return scores, config


def rank(corpus: list[dict], questions: list[dict], scores: np.ndarray,
         method: str, scope: str, task: str = "retrieval") -> list[dict]:
    indices = np.arange(len(corpus))
    by_report = {}
    if scope == "report":
        docs = np.array([unit["document_id"] for unit in corpus])
        for doc in {q["document_id"] for q in questions}:
            by_report[doc] = np.flatnonzero(docs == doc)

    results = []
    for question, row in zip(questions, scores, strict=True):
        pool = by_report[question["document_id"]] if scope == "report" else indices
        if len(pool) < report.TOP_K:
            raise ValueError(f"{question['question_id']}: fewer than {report.TOP_K} candidates")
        best = pool[np.argsort(row[pool])[::-1][:report.TOP_K]]
        hits = []
        for position, idx in enumerate(best, 1):
            item = corpus[idx]
            hits.append({
                "rank": position, "score": float(row[idx]), "object_id": item["object_id"],
                "document_id": item["document_id"], "report_year": item["report_year"],
                "page": item["page"], "object_type": item.get("object_type"),
                "page_type": item.get("page_type"), "text": item["text"],
            })
        results.append(report.bm25.scored_row(question, method, hits, task))
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    report.bm25.add_task(parser)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--revision", help="Pin a single model to a Hugging Face commit SHA.")
    parser.add_argument("--verify", action="store_true", help="Recheck this exact run with the dense collector.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--offline", action="store_true", help="Use locally cached models only.")
    parser.add_argument("--max-seq-length", type=int)
    precision = parser.add_mutually_exclusive_group()
    parser.set_defaults(precision="fp32")
    for dtype in ("fp16", "bf16"):
        precision.add_argument(f"--{dtype}", dest="precision", action="store_const", const=dtype,
                               help=f"Use {dtype.upper()} model weights on CUDA.")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--year-filter", action="store_true", help="Only search the specified report.")
    scope.add_argument("--global-only", action="store_true", help="Only search the full corpus.")
    args = parser.parse_args()
    if args.revision is not None and (len(args.models) != 1 or not re.fullmatch("[0-9a-f]{40}", args.revision)):
        parser.error("--revision requires one model and its full commit SHA.")
    if args.batch_size < 1 or (args.max_seq_length is not None and args.max_seq_length < 1):
        parser.error("Batch size and sequence length must be positive.")
    return args


def main() -> None:
    args = parse_args()
    check_model_support(args.models)
    corpus, questions, sources = report.bm25.load_inputs(args.task)
    print(f"Corpus: {sources['corpus']['path']} ({len(corpus)} units)")
    print(f"Benchmark: {sources['benchmark']['path']} ({len(questions)} text questions)")
    scopes = ["global", "report"]
    if args.year_filter:
        scopes = ["report"]
    elif args.global_only:
        scopes = ["global"]

    out = report.new_run(report.bm25.run_root(report.RUNS, args.task))
    results, settings = {}, {}
    for name in args.models:
        print(f"Encoding: {name}")
        scores, config = similarity_scores(name, corpus, questions, sources["corpus"]["sha256"], args)
        for scope in scopes:
            method = safe_name(name) + ("_year" if scope == "report" else "")
            rows = rank(corpus, questions, scores, method, scope, args.task)
            report.bm25.write_topk(out, method, rows)
            results[method] = rows
            settings[method] = {**config, "scope": scope}
    report.bm25.write_summary(out, "dense", args.task, results, settings, sources, len(corpus))
    if args.verify:
        report.collect(out, args.task, expected=results)


if __name__ == "__main__":
    main()

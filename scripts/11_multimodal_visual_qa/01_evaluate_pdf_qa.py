#!/usr/bin/env python3
"""V5 known-page diagnostic: same questions and pages, raw PDF text versus page images."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
report = import_module("05_dense.02_collect_dense_results")
bm25 = report.bm25
ASSETS = ROOT / "data/v5_pdf_pages"
RUNS = ROOT / "results/11_multimodal_visual_qa/pdf_runs"
SOURCES = ROOT / "manifests/source_manifest.csv"
if not SOURCES.exists():
    SOURCES = ROOT / "release/source_manifest.csv"
ARMS = ("page_text", "page_image")
DPI = 144
LIMIT = 256
SYSTEM = ("Use only the supplied report pages. Answer the question concisely. "
          "If the supplied evidence is insufficient, answer: Insufficient evidence.")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(data, out, indent=2, ensure_ascii=False)


def questions():
    rows, source = bm25.load_jsonl(bm25.BENCHMARK)
    if Counter(q["evidence_mapping_status"] for q in rows) != bm25.EXPECTED_COUNTS:
        raise ValueError("Unexpected V5 question counts")
    tasks = {}
    for q in rows:
        if q["evidence_mapping_status"] != "page_only":
            continue
        pages = q["gold_evidence_pages"]
        qid = q["question_id"]
        if (not qid or qid in tasks or not q["is_answerable"] or q["object_scoring_eligible"]
                or not pages or len(pages) != len(set(pages)) or any(type(n) != int or n < 1 for n in pages)):
            raise ValueError(f"Invalid PDF question: {qid}")
        tasks[qid] = {k: q[k] for k in bm25.QUESTION_FIELDS}
        tasks[qid]["pages"] = pages
    return tasks, source["sha256"]


def page_sources(tasks):
    with SOURCES.open(encoding="utf-8-sig", newline="") as stream:
        reports = {r["document_id"]: r for r in csv.DictReader(stream)}
    selected = {}
    for task in tasks.values():
        doc = task["document_id"]
        if doc not in reports or int(reports[doc]["year"]) != task["report_year"]:
            raise ValueError(f"Unknown report: {doc}")
        for page in task["pages"]:
            selected[f"{doc}_p{page:03d}"] = (reports[doc], page)
    return selected


def prepare(reports, dest):
    """Render each unique evidence page once. Publish only after all reports match."""
    import pymupdf

    if dest.exists():
        raise FileExistsError(dest)
    tasks, digest = questions()
    selected = page_sources(tasks)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "pages"
        stage.mkdir()
        files = {}
        for doc in sorted({q["document_id"] for q in tasks.values()}):
            pages = {k: pair for k, pair in selected.items() if pair[0]["document_id"] == doc}
            meta = next(iter(pages.values()))[0]
            pdf = reports / meta["filename"]
            if sha(pdf) != meta["sha256"]:
                raise ValueError(f"Wrong PDF version: {pdf}")
            with pymupdf.open(pdf) as report_pdf:
                for key, (_, number) in pages.items():
                    if number > len(report_pdf):
                        raise ValueError(f"Missing PDF page: {key}")
                    page = report_pdf[number - 1]
                    png, text = stage / f"{key}.png", stage / f"{key}.txt"
                    page.get_pixmap(dpi=DPI, colorspace=pymupdf.csRGB, alpha=False).save(str(png))
                    text.write_bytes(page.get_text("text", sort=True).encode("utf-8"))
                    files[key] = dict(pdf_sha256=meta["sha256"], page=number, png=sha(png), txt=sha(text))
        write_json(stage / "pages.json", dict(benchmark_sha256=digest, dpi=DPI,
                                              pymupdf=pymupdf.__version__, files=files))
        stage.rename(dest)


def check_assets(tasks, digest, folder):
    from PIL import Image

    path = folder / "pages.json"
    manifest = json.loads(path.read_bytes())
    selected = page_sources(tasks)
    if (manifest["benchmark_sha256"] != digest or manifest["dpi"] != DPI
            or set(manifest["files"]) != set(selected)):
        raise ValueError("Wrong benchmark or incomplete page set")
    for key, (meta, number) in selected.items():
        record = manifest["files"][key]
        png, text = folder / f"{key}.png", folder / f"{key}.txt"
        if (record["pdf_sha256"] != meta["sha256"] or record["page"] != number
                or sha(png) != record["png"] or sha(text) != record["txt"]):
            raise ValueError(f"Changed evidence: {key}")
        with Image.open(png) as img:
            img.verify()
        text.read_text(encoding="utf-8")
    print(f"{len(tasks)} PDF questions, {len(selected)} pages, {len(tasks)*2} paired inputs.")
    return sha(path)


def messages(task, arm, folder):
    content = [{"type": "text", "text": "Question: " + task["question"]}]
    for i, n in enumerate(task["pages"], 1):
        key = f"{task['document_id']}_p{n:03d}"
        content.append({"type": "text", "text": f"\n[{i}] {task['document_id']}, PDF page {n}:\n"})
        if arm == "page_text":
            content.append({"type": "text", "text": (folder / f"{key}.txt").read_text(encoding="utf-8")})
        elif arm == "page_image":
            content.append({"type": "image", "path": str(folder / f"{key}.png")})
        else:
            raise ValueError(arm)
    return [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": content}]


def load_generator(args):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Qwen3-VL requires a BF16-capable GPU for this runner")
    options = dict(revision=args.revision, local_files_only=args.offline)
    processor = AutoProcessor.from_pretrained(args.model, **options)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": 0}, **options).eval()

    @torch.inference_mode()
    def generate(chat):
        images = []
        for part in chat[1]["content"]:
            if part["type"] == "image":
                with Image.open(part["path"]) as img:
                    images.append(img.convert("RGB"))
        prompt = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[prompt], images=images or None, return_tensors="pt", truncation=False).to("cuda")
        inputs.pop("token_type_ids", None)
        length = inputs["input_ids"].shape[1]
        if length + LIMIT > model.config.text_config.max_position_embeddings:
            raise ValueError(f"Input too long: {length} tokens; no silent truncation")
        tokens = model.generate(**inputs, do_sample=False, max_new_tokens=LIMIT)[0, length:]
        return dict(response=processor.tokenizer.decode(tokens, skip_special_tokens=True).strip(),
                    input_tokens=length, output_tokens=len(tokens), reached_limit=len(tokens) == LIMIT)
    return generate


def score(out, tasks, digest):
    """Only now join references. Lexical diagnostics are not semantic correctness."""
    rows, source = bm25.load_jsonl(bm25.BENCHMARK)
    if source["sha256"] != digest:
        raise ValueError("Benchmark changed during generation")
    answers = {q["question_id"]: q["answer"] for q in rows if q["question_id"] in tasks}
    pairs = {}
    with (out / "predictions.jsonl").open("rb") as stream:
        for row in map(json.loads, stream):
            key = row["question_id"], row["arm"]
            if key in pairs or not row["response"].strip():
                raise ValueError(f"Duplicate or empty prediction: {key}")
            if row["question_id"] not in tasks or row["pages"] != tasks[row["question_id"]]["pages"]:
                raise ValueError(f"Wrong pages: {key}")
            pairs[key] = row
    if set(pairs) != {(qid, arm) for qid in tasks for arm in ARMS}:
        raise ValueError("Missing or unexpected predictions")
    review = []
    for qid, task in tasks.items():
        ref = answers[qid]
        item = dict(task, answer=ref)
        for arm in ARMS:
            result = pairs[qid, arm]
            pred = result["response"]
            item[arm] = pred
            item[arm + "_exact"] = int(pred.strip().casefold() == ref.strip().casefold())
            item[arm + "_at_limit"] = int(result["reached_limit"])
            item[arm + "_review"] = ""
        review.append(item)
    bm25.write_csv(out / "paired_review.csv", review)
    return {arm: {"n": len(tasks), "exact_matches": sum(r[arm + "_exact"] for r in review),
                  "at_token_limit": sum(r[arm + "_at_limit"] for r in review)} for arm in ARMS}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true", help="Render private assets from verified reports")
    action.add_argument("--check", action="store_true", help="Check all input pages offline")
    action.add_argument("--run", action="store_true", help="Run both arms using one model")
    parser.add_argument("--reports", type=Path, default=ROOT / "data/reports/en")
    parser.add_argument("--assets", type=Path, default=ASSETS)
    parser.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--revision")
    args = parser.parse_args(argv)
    if args.prepare:
        prepare(args.reports, args.assets)
    tasks, digest = questions()
    assets_hash = check_assets(tasks, digest, args.assets)
    if not args.run:
        return
    generate = load_generator(args)
    out = report.new_run(RUNS)
    print("Output:", out)
    predictions = out / "predictions.jsonl"
    with predictions.open("x", encoding="utf-8", newline="\n") as dst:
        for qid, task in tasks.items():
            for arm in ARMS:
                prediction = generate(messages(task, arm, args.assets))
                row = dict(question_id=qid, arm=arm, pages=task["pages"], **prediction)
                print(json.dumps(row, ensure_ascii=False), file=dst, flush=True)
    if check_assets(tasks, digest, args.assets) != assets_hash:
        raise ValueError("Pages changed during generation")
    metrics = score(out, tasks, digest)
    write_json(out / "summary.json", dict(model=args.model, revision=args.revision, max_new_tokens=LIMIT,
               benchmark_sha256=digest, assets_sha256=assets_hash, predictions_sha256=sha(predictions),
               task="known_page_qa", questions=len(tasks), metrics=metrics, system=SYSTEM))
    return out


if __name__ == "__main__":
    main()

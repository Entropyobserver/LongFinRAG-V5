"""Recreate the frozen V5 texts from the original reports and text-free block indices."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "results/02_eval_corpus/04_build_release"
VERSION = "20261213_780_v5"
CORPUS = BASE / "20261212_v1/eval_corpus.jsonl"


def verify(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def page_blocks(page, doc):
    raw = sorted(page.get_text("blocks"), key=lambda b: (round(b[1], 1), round(b[0], 1)))
    for i, block in enumerate(raw, 1):
        oid = f"{doc}_p{page.number + 1:03d}_b{i:03d}"
        yield oid, "\n".join(" ".join(line.split()) for line in block[4].splitlines() if line.strip())


def render(row, blocks):
    body, *context = (blocks[key] for key in row["source_object_ids"])
    style = row["format"]
    if style == "table_context":
        header = "\n".join(context)
        return (f"{row['document_id']}, PDF page {row['page']}.\n"
                f"Table context (source fragments):\n{header}\nRow:\n{body}")
    label = f"Equinor annual report {row['report_year']}, page {row['page']}, {row['object_type']}."
    if row["object_type"] == "table":
        label += " Candidate table, structure unverified."
    text = label + " " + " ".join(body.split())
    if style == "section":
        return f"Section: {context[0]}\n{text}"
    if style == "year_columns":
        # The reviewed rows share a three-year header and a separate group label.
        years = context[0].splitlines()[-3:]
        metric, *values = body.splitlines()[:4]
        columns = [f"{year}: {value}" for year, value in zip(years, values, strict=True)]
        return " | ".join([context[1], metric, *columns]) + "\n" + text
    if style != "plain":
        raise ValueError(f"Unknown text format: {style}")
    return text


def rebuild(reports, index, sources, output):
    import pymupdf

    with sources.open(encoding="utf-8-sig", newline="") as stream:
        manifest = list(csv.DictReader(stream))
    blocks = {}
    for entry in manifest:
        pdf = reports / entry["filename"]
        verify(pdf, entry["sha256"])
        with pymupdf.open(pdf) as doc:
            for page in doc:
                blocks.update(page_blocks(page, entry["document_id"]))

    with index.open("rb") as rows, output.open("xb") as dst:
        for line in rows:
            row = json.loads(line)
            text = render(row, blocks)
            # Preserve the frozen key order as well as the content.
            unit = {k: row[k] for k in ("object_id", "unit_id", "document_id", "report_year",
                                         "page", "object_type", "page_type")}
            unit.update(text=text, source_object_ids=row["source_object_ids"],
                        bbox=row["bbox"], sha256=row["sha256"])
            dst.write((json.dumps(unit, ensure_ascii=False) + "\n").encode("utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=ROOT / "data/reports/en")
    args = parser.parse_args()
    expected = json.loads((BASE / VERSION / "manifest.json").read_bytes())["files"]["corpus"]["sha256"]
    if not CORPUS.exists():
        CORPUS.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=CORPUS.parent) as tmp:
            candidate = Path(tmp) / CORPUS.name
            rebuild(args.reports, ROOT / "manifests/corpus_index.jsonl",
                    ROOT / "manifests/source_manifest.csv", candidate)
            verify(candidate, expected)
            # Windows rename is exclusive. On POSIX use link to avoid overwriting a concurrent build.
            if os.name == "nt":
                candidate.rename(CORPUS)
            else:
                CORPUS.hardlink_to(candidate)
    verify(CORPUS, expected)
    print(f"Verified: {CORPUS} ({expected})")


if __name__ == "__main__":
    main()

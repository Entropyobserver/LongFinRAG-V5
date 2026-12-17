"""Offline checks for the V5 rank audit; no model, index or private corpus required."""

import csv
import json
import sys
import tempfile
import unittest
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
audit = import_module("08_error_analysis.01_analyze_retrieval_errors")
cases = import_module("08_error_analysis.02_select_error_cases")
bm25 = audit.bm25


class ErrorAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.units = {
            str(i): dict(object_id=str(i), page=page, document_id="R" if i != 13 else "X",
                         text=f"source {i}", report_year=2022)
            for i, page in enumerate([8, 8, 11, 12, 8, 7, 16, 16, 17, 18, 19, 20, 21, 8])
        }
        self.q = dict(question_id="q", question="Question", question_type="multi", answer="Answer",
                      document_id="R", report_year=2022, gold_evidence_pages=[8, 16],
                      gold_evidence_object_ids=["0", "1"],
                      acceptable_complete_object_id_sets=[["0", "1"], ["2", "3"]])
        self.sources = {"corpus": {"sha256": "c"}, "benchmark": {"sha256": "q"}}
        self.enterContext(patch.object(audit, "RUNS", self.root / "analysis_runs"))
        self.enterContext(patch.object(bm25, "load_inputs", return_value=(
            list(self.units.values()), [self.q], self.sources)))

    def test_priority_and_reference_only_pages(self):
        for ids, expected in [
            ("23", "complete"), ("02", "partial"), ("04", "partial"),
            ("45", "same_page_wrong_object"), ("56", "adjacent_page"),
            ("6", "same_report_wrong_page"), (["13"], "wrong_report")
        ]:
            result = audit.classify(self.q, [self.units[i] for i in ids], self.units)
            self.assertEqual(result["status"], expected)
            self.assertEqual(result["text_pages"], [8, 11, 12])

    def ranking(self, name="bm25", scope="global", ids=range(10)):
        run = self.root / name
        run.mkdir()
        hits = [dict(self.units[str(i)], rank=r) for r, i in enumerate(ids, 1)]
        rows = [bm25.scored_row(self.q, name, hits)]
        bm25.write_topk(run, name, rows)
        tag = "bm25" if name == "bm25_year" else name
        bm25.write_summary(run, tag, "retrieval", {name: rows}, {name: {"scope": scope}},
                           self.sources, len(self.units))
        return run / f"{name}_topk.jsonl"

    def test_outputs_compare_like_scopes_only_and_never_overwrite(self):
        files = [self.ranking(), self.ranking("dense", ids=range(3, 13)),
                 self.ranking("reranker", "report")]
        args = ["--inputs", *map(str, files)]
        out = audit.main(args)
        self.assertNotEqual(audit.main(args), out)
        with (out / "overall.csv").open(newline="") as stream:
            self.assertEqual([r["complete"] for r in csv.DictReader(stream)], ["1", "0", "1"])
        case_args = ["--run-dir", str(out)]
        first, second = cases.main(case_args), cases.main(case_args)
        self.assertNotEqual(first, second)
        self.assertEqual((first / "review.csv").read_bytes(), (second / "review.csv").read_bytes())
        with (first / "review.csv").open(newline="") as stream:
            self.assertEqual({r["method"] for r in csv.DictReader(stream)}, {"bm25", "dense"})
        (out / "by_question.jsonl").write_text("", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Changed analysis"):
            cases.main(case_args)

    def test_wrong_version_missing_questions_and_duplicate_rankings_fail_closed(self):
        file = self.ranking()
        with self.assertRaisesRegex(ValueError, "Duplicate method"):
            audit.main(["--inputs", str(file), str(file)])
        with patch.dict(self.sources["benchmark"], sha256="wrong"):
            with self.assertRaisesRegex(ValueError, "Different benchmark"):
                audit.main(["--inputs", str(file)])
        file.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "missing"):
            audit.main(["--inputs", str(file)])
        self.assertFalse(audit.RUNS.exists())

    def test_only_single_object_chunks_and_recomputed_hits(self):
        path = self.ranking("object_bm25")
        manifest = path.parent / "object_bm25_summary.json"
        data = json.loads(manifest.read_bytes())
        data["settings"]["object_bm25"] = dict(strategy="object", chunks=len(self.units), scope="year")
        manifest.rename(path.parent / "chunking_summary.json")
        (path.parent / "chunking_summary.json").write_text(json.dumps(data))
        row = json.loads(path.read_bytes())
        row["complete_hit_at_10"] = False
        for hit in row["top_k"]:
            oid, page = hit.pop("object_id"), hit.pop("page")
            hit.update(chunk_id=oid, member_object_ids=[oid], member_count=1, pages=[page], center_page=page)
        path.write_text(json.dumps(row))
        with patch.dict(audit.ROOTS, {"chunking": self.root}, clear=True):
            self.assertEqual(audit.discover(), [path])
            out = audit.main([])
        self.assertEqual(json.loads((out / "by_question.jsonl").read_bytes())["status"], "complete")
        row["top_k"][0]["member_object_ids"].append("5")
        path.write_text(json.dumps(row))
        with self.assertRaisesRegex(ValueError, "single-object"):
            audit.main(["--inputs", str(path)])

    def test_wrong_report_and_incomplete_top_ten_fail_closed(self):
        path = self.ranking("bm25_year", "report", range(4, 14))
        with self.assertRaisesRegex(ValueError, "outside"):
            audit.main(["--inputs", str(path)])
        row = json.loads(path.read_bytes())
        row["top_k"].pop()
        path.write_text(json.dumps(row))
        with self.assertRaisesRegex(ValueError, "distinct hits"):
            audit.main(["--inputs", str(path)])

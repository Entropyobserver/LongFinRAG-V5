"""Offline: synthetic objects, a tiny two-page PDF, and stand-ins for both GPU models."""

import json
import sys
import tempfile
import unittest
from importlib import import_module
from pathlib import Path
from unittest.mock import Mock, patch

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
rr = import_module("07_reranker.01_evaluate_reranker")
pdf = import_module("11_multimodal_visual_qa.01_evaluate_pdf_qa")
builder = import_module("10_end_to_end.01_build_e2e_inputs")
bm25 = rr.bm25


class RerankTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.units = [dict(object_id=str(i), document_id="d", page=i+1, report_year=2020,
                           text=f"original {i}") for i in range(12)]
        self.q = dict(question_id="q", report_year=2020, document_id="d", question="Question?",
                      question_type="fact", gold_evidence_pages=[12], gold_evidence_object_ids=["11"],
                      acceptable_complete_object_id_sets=[["11"], ["10", "9"]])
        self.sources = {"benchmark": {"sha256": "qhash"}, "corpus": {"sha256": "chash"}}
        self.enterContext(patch.object(bm25, "load_inputs", return_value=(self.units, [self.q], self.sources)))
        self.enterContext(patch.object(rr, "RUNS", self.root / "reranker_runs"))
        self.model = Mock()
        self.model.predict.side_effect = lambda pairs, **kw: [int(text.split()[-1]) for _, text in pairs]
        self.load = self.enterContext(patch.object(rr, "load_model", return_value=self.model))

    def hybrid(self, task="retrieval"):
        method = "hybrid_test"
        def ranking(indices):
            hits = [dict(self.units[i], rank=n+1, score=1.0) for n, i in enumerate(indices)]
            return bm25.scored_row(self.q, "source", hits, task)
        rows = rr.hybrid.fuse_pair([ranking(range(10))], [ranking(range(1, 11))], method, task)
        bm25.write_topk(self.root, method, rows)
        path = self.root / f"{method}_topk.jsonl"
        settings = {method: {"scope": "report", "union_sha256": pdf.sha(path)}}
        bm25.write_summary(self.root, "hybrid", task, {method: rows}, settings, self.sources, 12)
        return path

    def test_promotes_eleventh_and_recomputes_complete_groups(self):
        path = self.hybrid()
        args = ["--inputs", str(path)]
        rr.main(args + ["--check"])
        self.load.assert_not_called()
        self.assertFalse(json.loads(path.read_bytes())["complete_hit_at_10"])
        out = rr.main(args)
        row = json.loads(next(out.glob("*_topk.jsonl")).read_bytes())
        self.assertEqual(len(row["top_k"]), 10)
        self.assertEqual(row["top_k"][0]["object_id"], "10")
        self.assertEqual(row["matched_object_ids"], ["10", "9"])
        self.assertEqual(rr.metrics([row])["complete_recall_at_1"], 0)
        self.assertEqual(rr.metrics([row])["complete_recall_at_3"], 1)
        with self.assertRaises(FileExistsError):
            rr.main(args + ["--output-dir", str(out)])

    def test_blind_task_does_not_export_labels(self):
        path = self.hybrid("refusal")
        out = rr.main(["--inputs", str(path), "--task", "refusal"])
        file = next(out.glob("*_topk.jsonl"))
        self.assertEqual(set(json.loads(file.read_bytes())), {*bm25.QUESTION_FIELDS, "top_k", "method"})
        with patch("sys.argv", ["input", "--task", "refusal", "--reranker-results", str(file)]):
            rows, summary = builder.build_refusal_inputs(builder.parse_args())
        self.assertEqual(len(rows), 1)
        self.assertIn("rerank", summary["settings"][0])
        self.assertNotIn("gold_answer", rows[0])

    def test_invalid_inputs_stop_before_model_loading(self):
        path = self.hybrid()
        with self.assertRaisesRegex(ValueError, "Different task"):
            rr.main(["--inputs", str(path), "--task", "refusal"])
        row = json.loads(path.read_bytes())
        row["candidate_object_ids"][-1] = "11"
        path.write_text(json.dumps(row), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Changed hybrid"):
            rr.main(["--inputs", str(path)])
        self.load.assert_not_called()

    def test_invalid_scores_never_publish_summary(self):
        path = self.hybrid()
        self.model.predict.side_effect = None
        for scores in ([1], [float("nan")] * 11):
            self.model.predict.return_value = scores
            with self.assertRaisesRegex(ValueError, "scores"):
                rr.main(["--inputs", str(path)])
        self.assertFalse(list(rr.RUNS.glob("*/reranker_summary.json")))


class PageTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.assets = root / "assets"
        self.path = root / "report.pdf"
        with pymupdf.open() as doc:
            for n in (1, 2):
                doc.new_page(width=200, height=120).insert_text((20, 45), f"Source {n}")
            doc.save(self.path)
        sources = root / "sources.csv"
        sources.write_text(f"document_id,year,filename,sha256\nd,2017,report.pdf,{pdf.sha(self.path)}\n")
        self.enterContext(patch.multiple(pdf, ASSETS=self.assets, SOURCES=sources, RUNS=root / "runs"))
        self.rows = [dict(question_id="q", question="What?", answer="GOLD_ONLY", report_year=2017,
                          document_id="d", is_answerable=True, object_scoring_eligible=False,
                          evidence_mapping_status="page_only", gold_evidence_pages=[2, 1]),
                     dict(question_id="other", evidence_mapping_status="mapped")]
        self.enterContext(patch.object(pdf.bm25, "EXPECTED_COUNTS", {"page_only": 1, "mapped": 1}))
        self.enterContext(patch.object(pdf.bm25, "load_jsonl", return_value=(self.rows, {"sha256": "abc"})))
        self.mock = self.enterContext(patch.object(pdf, "load_generator"))
        self.mock.return_value.return_value = dict(response="GOLD_ONLY", reached_limit=False)

    def test_known_pages_both_arms_without_gold(self):
        pdf.main(["--prepare", "--reports", str(self.path.parent)])
        pdf.main(["--check"])
        self.mock.assert_not_called()
        out = pdf.main(["--run"])
        calls = self.mock.return_value.call_args_list
        self.assertEqual(len(calls), 2)
        text, image = [str(c.args[0]) for c in calls]
        self.assertNotIn("GOLD_ONLY", text + image)
        self.assertLess(text.index("Source 2"), text.index("Source 1"))
        self.assertNotIn("Source 2", image)
        self.assertLess(image.index("p002.png"), image.index("p001.png"))
        summary = json.loads((out / "summary.json").read_bytes())
        self.assertEqual(summary["metrics"]["page_image"]["exact_matches"], 1)
        with self.assertRaises(FileExistsError):
            pdf.main(["--prepare", "--reports", str(self.path.parent)])

    def test_missing_asset_or_changed_pdf_blocks_generation(self):
        pdf.main(["--prepare", "--reports", str(self.path.parent)])
        (self.assets / "d_p001.png").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "Changed evidence"):
            pdf.main(["--run"])
        self.mock.assert_not_called()
        self.path.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "Wrong PDF"):
            pdf.prepare(self.path.parent, self.path.parent / "new")

    def test_missing_prediction_is_not_a_completed_run(self):
        pdf.main(["--prepare", "--reports", str(self.path.parent)])
        self.mock.return_value.return_value = dict(response="", reached_limit=False)
        with self.assertRaisesRegex(ValueError, "empty"):
            pdf.main(["--run"])
        self.assertFalse(list(pdf.RUNS.glob("*/summary.json")))

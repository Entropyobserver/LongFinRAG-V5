"""Offline tests: synthetic vectors only, no model loading or real retrieval."""

import csv
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "05_dense" / "01_evaluate_dense.py"
spec = importlib.util.spec_from_file_location("dense", SCRIPT)
dense = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dense)
report = dense.report
bm25 = report.bm25


def save(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class ModelTests(unittest.TestCase):
    def test_prompts(self):
        for name in ("intfloat/e5-large-v2", "nvidia/Nemotron-3-Embed-8B-BF16"):
            self.assertEqual(dense.prefixes(name), ("passage: ", "query: "))
        self.assertEqual(dense.prefixes("BAAI/bge-m3"), ("", ""))
        for size in ("0.6B", "4B", "8B"):
            self.assertEqual(dense.prefixes(f"Qwen/Qwen3-Embedding-{size}"), ("", dense.INSTRUCTION))
        self.assertEqual(dense.prefixes("microsoft/harrier-oss-v1-27b"), ("", dense.INSTRUCTION))
        self.assertTrue(dense.INSTRUCTION.endswith("\nQuery: "))

    def test_nemotron_preflight_only_applies_when_selected(self):
        with patch.object(dense, "version", return_value="4.51.0") as version:
            dense.check_model_support(dense.DEFAULT_MODELS)
            version.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, "transformers>=5.2.0"):
                dense.check_model_support(["nvidia/Nemotron-3-Embed-8B-BF16"])
            version.side_effect = ["5.2.0", "5.4.1"]
            dense.check_model_support(["nvidia/Nemotron-3-Embed-8B-BF16"])

    def test_loads_directly_in_requested_precision_and_rejects_cpu_fallback(self):
        torch, st = Mock(), Mock()
        version = self.enterContext(patch.object(dense, "version", return_value="5.2.0"))
        torch.cuda.is_available.return_value = True
        torch.cuda.is_bf16_supported.return_value = True
        args = Mock(precision="bf16", offline=True, max_seq_length=None, revision="a" * 40)
        with patch.dict(sys.modules, torch=torch, sentence_transformers=st):
            dense.load_model("nvidia/Nemotron-3-Embed-8B-BF16", args)
            opts = st.SentenceTransformer.call_args.kwargs
            self.assertEqual(opts["model_kwargs"], {"dtype": torch.bfloat16, "attn_implementation": "sdpa"})
            self.assertEqual(opts["processor_kwargs"]["padding_side"], "left")
            self.assertEqual(opts["revision"], args.revision)
            self.assertTrue(opts["local_files_only"])
            torch.cuda.is_bf16_supported.return_value = False
            with self.assertRaisesRegex(RuntimeError, "BF16"):
                dense.load_model("microsoft/harrier-oss-v1-27b", args)
            version.return_value = "4.51.0"
            args.precision = "fp16"
            dense.load_model("BAAI/bge-m3", args)
            self.assertEqual(st.SentenceTransformer.call_args.kwargs["model_kwargs"]["torch_dtype"], torch.float16)
            torch.cuda.is_available.return_value = False
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                dense.load_model("BAAI/bge-m3", args)
            self.assertEqual(st.SentenceTransformer.call_count, 2)


class DenseTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.enterContext(patch.multiple(
            bm25, CORPUS=root / "units.jsonl", BENCHMARK=root / "bank.jsonl",
            EXPECTED_UNITS=12, EXPECTED_COUNTS={"mapped": 2, "page_only": 1, "unanswerable": 1},
        ))
        self.enterContext(patch.multiple(
            report, RUNS=root / "dense_runs", SUMMARIES=root / "summary_runs",
        ))
        self.enterContext(patch.object(dense, "CACHE", root / "cache" / "versioned"))
        self.enterContext(patch("builtins.print"))
        self.model = Mock(max_seq_length=512)
        self.model.encode.side_effect = self.fake_encode
        self.enterContext(patch.object(dense, "load_model", return_value=self.model))

        self.units = [
            {"object_id": str(i), "document_id": "annual", "report_year": 2017,
             "page": 7, "text": f"Unit {i}"} for i in range(12)
        ]
        self.units[0]["text"] = "Long evidence " * 100 + "END"
        self.units[-1].update(document_id="other", report_year=2018)
        self.q = {
            "question_id": "q1", "question": "Which amounts?", "question_type": "multi_hop_cross_section",
            "report_year": 2017, "document_id": "annual", "is_answerable": True,
            "object_scoring_eligible": True, "evidence_mapping_status": "mapped",
            "gold_evidence_object_ids": ["0", "10"], "gold_evidence_pages": [7],
            "acceptable_complete_object_id_sets": [["0", "10"], ["1", "9"]],
        }
        bank = [
            self.q, dict(self.q, question_id="q2", question="Which unit?", question_type="fact",
                         gold_evidence_object_ids=["0"], acceptable_complete_object_id_sets=[["0"]]),
            {"question_id": "pdf", "evidence_mapping_status": "page_only"},
            {"question_id": "refusal", "evidence_mapping_status": "unanswerable"},
        ]
        save(bm25.CORPUS, self.units)
        save(bm25.BENCHMARK, bank)

    @staticmethod
    def fake_encode(texts, **kwargs):
        if len(texts) == 2:
            return np.array([[1.0, 0.0], [1.0, 0.0]])
        # The other report pushes object 9 from rank 10 to rank 11.
        x = np.array([0.9 - 0.07 * i for i in range(11)] + [1.0])
        return np.column_stack([x, np.sqrt(1 - x**2)])

    def evaluate(self, *args):
        with patch("sys.argv", ["dense", "--models", "test/e5", *args]):
            dense.main()
        return report.latest_run()

    def test_both_scopes_same_scoring_as_bm25(self):
        run = self.evaluate()
        self.assertEqual(self.model.encode.call_count, 2)
        self.assertEqual(self.model.encode.call_args_list[0].args[0][0], "passage: " + self.units[0]["text"])
        self.assertEqual(self.model.encode.call_args_list[1].args[0][0], "query: Which amounts?")
        for suffix, expected in [("", []), ("_year", ["1", "9"])]:
            rows, _ = bm25.load_jsonl(run / f"test__e5{suffix}_topk.jsonl")
            self.assertEqual([row["question_id"] for row in rows], ["q1", "q2"])
            first = rows[0]
            hits = first["top_k"]
            self.assertEqual(len(hits), 10)
            self.assertEqual(any(h["document_id"] == "other" for h in hits), not suffix)
            self.assertTrue(any(h["text"].endswith("END") for h in hits))
            self.assertEqual(first["matched_object_ids"], expected)
            self.assertEqual(first["complete_hit_at_10"], bool(expected))
            self.assertEqual(first["matched_object_ids"], bm25.matched_group(self.q["acceptable_complete_object_id_sets"], hits))
        with (run / "dense_overall.csv").open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([float(r["complete_recall_at_10"]) for r in rows], [0.5, 1.0])

    def test_collector_rescores_only_one_completed_run(self):
        old = self.evaluate("--global-only")
        latest = self.evaluate("--year-filter")
        self.assertNotEqual(old, latest)
        (report.RUNS / "99999999T000000000000Z").mkdir()
        self.assertEqual(report.latest_run(), latest)
        path = latest / "test__e5_year_topk.jsonl"
        rows, _ = bm25.load_jsonl(path)
        rows[0].update(complete_hit_at_10=False, matched_object_ids=[])
        save(path, rows)
        saved = {p: p.read_bytes() for root in (old, latest) for p in root.iterdir()}
        report.collect(latest)
        report.collect(old)
        self.assertTrue(all(path.read_bytes() == data for path, data in saved.items()))
        reports = [json.loads(p.read_text(encoding="utf-8")) for p in report.SUMMARIES.glob("*/dense_summary.json")]
        self.assertEqual(len(reports), 2)
        self.assertEqual({r["overall"][0]["method"]: r["overall"][0]["complete_hits_at_10"]
                          for r in reports}, {"test__e5": 1, "test__e5_year": 2})

    def test_collector_rejects_missing_duplicate_and_wrong_report(self):
        run = self.evaluate("--year-filter")
        path = run / "test__e5_year_topk.jsonl"
        rows, _ = bm25.load_jsonl(path)
        for bad in (rows[:1], [rows[0], rows[0]]):
            save(path, bad)
            with self.assertRaises(ValueError):
                report.collect(run)
        rows[0]["top_k"][0].update(self.units[-1])
        save(path, rows)
        with self.assertRaisesRegex(ValueError, "outside"):
            report.collect(run)
        self.assertFalse(report.SUMMARIES.exists())

    def test_changed_corpus_rejected_and_cached_separately(self):
        run = self.evaluate()
        self.units[0]["text"] = "Replacement"
        save(bm25.CORPUS, self.units)
        with self.assertRaisesRegex(ValueError, "Different corpus"):
            report.collect(run)
        self.evaluate()
        self.assertEqual(len(list(dense.CACHE.glob("*.npy"))), 2)

    def test_verify_uses_own_run_and_cache_is_revision_and_precision_specific(self):
        with patch.object(report, "latest_run", side_effect=AssertionError("must use own run")):
            with patch("sys.argv", ["dense", "--models", "test/e5", "--verify", "--revision", "a" * 40]):
                dense.main()
        first = report.latest_run()
        checked = next(report.SUMMARIES.glob("*/dense_summary.json"))
        summary = json.loads(checked.read_text(encoding="utf-8"))
        self.assertEqual(Path(summary["source_run"]), first)
        self.assertEqual(len(summary["settings"]), 2)
        self.evaluate("--revision", "a" * 40, "--offline")
        self.assertEqual(self.model.encode.call_count, 3)  # Corpus once, queries twice.
        self.evaluate("--revision", "b" * 40)
        self.evaluate("--revision", "b" * 40, "--bf16")
        self.assertEqual(len(list(dense.CACHE.glob("*.npy"))), 3)

    def test_verification_fails_if_a_scope_disappears_or_collector_fails(self):
        run = self.evaluate()
        with self.assertRaisesRegex(ValueError, "differ"):
            report.collect(run, expected={})
        with patch.object(report, "collect", side_effect=ValueError("incomplete")):
            with self.assertRaisesRegex(ValueError, "incomplete"):
                self.evaluate("--verify")

    def test_invalid_vectors_are_not_cached(self):
        self.model.encode.side_effect = None
        self.model.encode.return_value = np.full((len(self.units), 2), np.nan)
        with self.assertRaisesRegex(ValueError, "Invalid corpus vectors"):
            self.evaluate()
        self.assertFalse(dense.CACHE.exists())

    def test_failed_or_colliding_runs_do_not_overwrite_results(self):
        run = self.evaluate()
        with patch.object(report, "datetime") as clock:
            clock.now.return_value.strftime.return_value = run.name
            with self.assertRaises(FileExistsError):
                self.evaluate()
        self.model.encode.side_effect = RuntimeError("offline test")
        with self.assertRaisesRegex(RuntimeError, "offline test"):
            self.evaluate()
        self.assertEqual(report.latest_run(), run)


if __name__ == "__main__":
    unittest.main()

import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "04_bm25" / "01_evaluate_bm25.py"
spec = importlib.util.spec_from_file_location("bm25", SCRIPT)
bm25 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bm25)


class CompleteEvidenceTests(unittest.TestCase):
    groups = [["a", "b"], ["c", "d"]]

    def test_old_manifests_and_new_paths_resolve_to_the_same_release(self):
        self.assertEqual(bm25.FROZEN.name, "04_build_release")
        for alias in ("frozen", "benchmark_release", "04_build_release"):
            for path in (bm25.BENCHMARK, bm25.CORPUS, bm25.PAIRS / "questions_120.jsonl"):
                old = bm25.FROZEN.with_name(alias) / path.relative_to(bm25.FROZEN)
                self.assertEqual(bm25.release_path(old), path)
        paired = bm25.FROZEN.with_name("03_build_refusal_pairs") / "refusal_120/20261213_v3"
        self.assertEqual(bm25.release_path(paired), bm25.PAIRS)

    def match(self, *ids):
        hits = [{"object_id": oid, "page": 7} for oid in ids]
        return bm25.matched_group(self.groups, hits)

    def test_partial_mixed_or_same_page_is_not_a_hit(self):
        self.assertEqual(self.match("a"), [])
        self.assertEqual(self.match("b", "c"), [])
        self.assertEqual(self.match("different_block"), [])

    def test_either_complete_group_counts_once(self):
        self.assertEqual(self.match("d", "c"), ["c", "d"])
        self.assertEqual(self.match("b", "a", "d", "c"), ["a", "b"])

    def test_rank_ten_counts_but_eleven_does_not(self):
        fillers = [str(i) for i in range(9)]
        self.assertEqual(self.match("a", *fillers[:8], "b"), ["a", "b"])
        self.assertEqual(self.match("a", *fillers, "b"), [])


class BM25RunTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.out = root / "bm25_runs"
        settings = patch.multiple(
            bm25, CORPUS=root / "units.jsonl", BENCHMARK=root / "questions.jsonl",
            OUTPUT_ROOT=self.out, EXPECTED_UNITS=12,
            EXPECTED_COUNTS={"mapped": 2, "page_only": 1, "unanswerable": 1},
        )
        settings.start()
        self.addCleanup(settings.stop)
        self.units = [
            {"object_id": str(i), "document_id": "annual", "report_year": 2020,
             "page": 7, "text": f"Report paragraph item{i}"} for i in range(12)
        ]
        self.units[0]["text"] = "petroleum " + "paragraph " * 150 + "LAST WORD"
        self.units[-1].update(document_id="other", report_year=2021, text="petroleum")
        self.question = {
            "question_id": "q1", "question": "petroleum", "question_type": "fact",
            "report_year": 2020, "document_id": "annual", "is_answerable": True,
            "object_scoring_eligible": True, "evidence_mapping_status": "mapped",
            "gold_evidence_object_ids": ["0"], "gold_evidence_pages": [7],
            "acceptable_complete_object_id_sets": [["0"]],
        }
        self.bank = [
            self.question, dict(self.question, question_id="q2", question_type="other"),
            {"question_id": "pdf", "evidence_mapping_status": "page_only"},
            {"question_id": "refusal", "evidence_mapping_status": "unanswerable"},
        ]
        self.save_inputs()

    def save_inputs(self):
        for path, rows in [(bm25.CORPUS, self.units), (bm25.BENCHMARK, self.bank)]:
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def test_only_text_questions_and_both_search_scopes(self):
        corpus, questions, _ = bm25.load_inputs()
        self.assertEqual([q["question_id"] for q in questions], ["q1", "q2"])
        for method in ("bm25", "bm25_year"):
            result = bm25.run_bm25(corpus, questions, method)[0]
            hits = {row["object_id"]: row for row in result["top_k"]}
            self.assertEqual(len(hits), 10)
            self.assertEqual("11" in hits, method == "bm25")
            self.assertTrue(hits["0"]["text"].endswith("LAST WORD"))
            self.assertTrue(result["complete_hit_at_10"])

    def test_invalid_alternate_evidence_is_rejected(self):
        for group in ([], ["missing"], ["11"], ["0", "0"]):
            with self.subTest(group=group):
                self.question["acceptable_complete_object_id_sets"] = [["0"], group]
                self.save_inputs()
                with self.assertRaisesRegex(ValueError, "q1"):
                    bm25.load_inputs()

    def test_incomplete_or_duplicate_inputs_are_rejected(self):
        self.units[1]["object_id"] = "0"
        self.save_inputs()
        with self.assertRaisesRegex(ValueError, "duplicate object_id"):
            bm25.load_inputs()
        self.units.pop()
        self.save_inputs()
        with self.assertRaisesRegex(ValueError, "Unexpected inputs"):
            bm25.load_inputs()

    def test_summary_counts_questions_not_individual_blocks(self):
        rows = [{"method": "bm25", "complete_hit_at_10": value} for value in (True, False)]
        self.assertEqual(bm25.aggregate(rows)["complete_hits_at_10"], 1)
        self.assertEqual(bm25.aggregate(rows)["complete_recall_at_10"], 0.5)

    def test_runs_are_separate_and_timestamp_collision_fails(self):
        legacy = self.out.parent / "bm25_overall.csv"
        legacy.write_text("original", encoding="utf-8")
        with patch("sys.argv", ["bm25"]), patch("builtins.print"), patch.object(bm25, "datetime") as clock:
            clock.now.return_value.strftime.side_effect = ["first", "second", "first"]
            bm25.main()
            first = self.out / "first"
            saved = {path: path.read_bytes() for path in first.iterdir()}
            bm25.main()
            with self.assertRaises(FileExistsError):
                bm25.main()
        self.assertEqual(legacy.read_text(encoding="utf-8"), "original")
        self.assertEqual(saved, {path: path.read_bytes() for path in first.iterdir()})
        self.assertTrue((self.out / "second" / "bm25_summary.json").is_file())
        summary = json.loads((first / "bm25_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["text_questions"], 2)
        self.assertEqual([row["complete_hits_at_10"] for row in summary["overall"]], [2, 2])
        with (first / "bm25_by_type.csv").open(encoding="utf-8") as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 4)


if __name__ == "__main__":
    unittest.main()

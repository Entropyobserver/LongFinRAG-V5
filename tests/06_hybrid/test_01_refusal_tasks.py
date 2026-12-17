"""Exercise both tasks with a tiny corpus, synthetic scores and offline answers."""

import json
import sys
import tempfile
import unittest
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
dense = import_module("05_dense.01_evaluate_dense")
report = dense.report
bm25 = report.bm25
hybrid = import_module("06_hybrid.01_evaluate_hybrid")
generation = import_module("10_end_to_end.02_run_e2e_generation")
builder = generation.builder
metrics = import_module("10_end_to_end.03_compute_e2e_objective_metrics")


def save(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def run(module, *flags):
    with patch("sys.argv", ["test", "--task", "refusal", *flags]):
        module.main()


class PairedTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        results = root / "results"
        self.enterContext(patch.multiple(
            bm25, PAIRS=root, PAIR_COUNT=2, CORPUS=root / "units.jsonl", EXPECTED_UNITS=24,
            OUTPUT_ROOT=results / "04_bm25" / "bm25_runs", BENCHMARK=root / "bank.jsonl",
            EXPECTED_COUNTS={"mapped": 1},
        ))
        self.enterContext(patch.multiple(report, RUNS=results / "05_dense" / "dense_runs",
                                         SUMMARIES=results / "05_dense" / "summary_runs"))
        self.enterContext(patch.object(hybrid, "RUNS", results / "06_hybrid" / "hybrid_runs"))
        self.enterContext(patch.multiple(builder, PROJECT_ROOT=root, REFUSAL_ROOT=results / "paired"))
        self.enterContext(patch("builtins.print"))
        self.enterContext(patch.object(generation, "load_dotenv"))
        self.chat = self.enterContext(patch.object(generation, "chat_completion", side_effect=self.reply))
        self.enterContext(patch.object(dense, "similarity_scores", return_value=(
            np.tile(np.arange(24), (4, 1)), {"model": "offline"})))

        units = [{"document_id": f"report{2020 + i // 12}", "report_year": 2020 + i // 12, "object_id": str(i),
                  "page": i + 1, "text": f"Production annual cost asset{i}"}
                 for i in range(24)]
        save(bm25.CORPUS, units)
        self.questions = [{"question_id": f"q{i}", "question": f"Production asset{i}?",
                           "report_year": 2020 + i % 2, "document_id": f"report{2020 + i % 2}"}
                          for i in range(4)]
        self.key = [{"question_id": q["question_id"], "report_year": q["report_year"],
                     "pair_id": str(i % 2), "is_answerable": i < 2,
                     "answer": "42%" if i < 2 else "Insufficient evidence."}
                    for i, q in enumerate(self.questions)]
        self.lock("questions_120.jsonl", self.questions)

    def lock(self, name, rows):
        path = bm25.PAIRS / name
        save(path, rows)
        lock = bm25.PAIRS / "lock.json"
        files = json.loads(lock.read_text())["files"] if lock.exists() else {}
        files[name] = builder.digest(path)
        lock.write_text(json.dumps({"files": files}), encoding="utf-8")

    @staticmethod
    def reply(**kwargs):
        prompt = kwargs["prompt"]
        if "Production asset0?" in prompt:
            return "42% [1]", {}
        if "Production asset3?" in prompt:
            return "99%", {}
        return "Insufficient evidence.", {}

    def prepare(self):
        bm25.main(["--task", "refusal"])
        run(builder)
        return bm25.latest(builder.REFUSAL_ROOT, "summary.json")

    def test_blind_rankings_and_prompts_for_all_methods(self):
        bm25.main(["--task", "refusal"])
        run(dense, "--models", "offline", "--verify")
        self.assertTrue(list((report.SUMMARIES.parent / "refusal_summary_runs").glob("*/dense_summary.json")))
        run(hybrid, "--setting", "unrestricted")
        run(hybrid)
        run(builder, "--retrievers", "bm25", "dense", "hybrid")
        _, items = builder.read_blind_inputs(None)
        self.assertEqual(len(items), 12)
        forbidden = {"answer", "pair_id", "is_answerable", "gold_answer", "gold_evidence_pages",
                     "acceptable_complete_object_id_sets", "complete_hit_at_10", "question_type"}
        for row in items:
            self.assertFalse(forbidden.intersection(row))
            self.assertEqual(len(row["provided_evidence"]), 10)
            self.assertTrue(all(u["document_id"] == row["document_id"] for u in row["provided_evidence"]))
            self.assertNotIn("42%", row["prompt"])
        self.assertFalse(bm25.OUTPUT_ROOT.exists())
        self.assertFalse(report.RUNS.exists())
        self.assertFalse(hybrid.RUNS.exists())
        root = bm25.run_root(hybrid.RUNS, "refusal")
        file = next(bm25.latest(root, "hybrid_unrestricted_summary.json").glob("*_topk.jsonl"))
        self.assertFalse(forbidden.intersection(builder.load_jsonl(file)[0]))
        run(builder, "--hybrid-results", str(file))
        _, items = builder.read_blind_inputs(None)
        self.assertEqual(len(items), 4)
        self.assertTrue(any(hit["document_id"] != items[0]["document_id"]
                            for hit in items[0]["provided_evidence"]))

    def test_only_scorer_reads_key_and_results_are_not_overwritten(self):
        folder = self.prepare()
        run(generation, "--dry-run")
        self.chat.assert_not_called()
        self.assertFalse((folder / "generation_runs").exists())
        run(generation, "--sleep", "0", "--models", "a", "b")
        self.assertEqual(self.chat.call_count, 8)
        out = bm25.latest(folder / "generation_runs", "summary.json")
        generated = builder.load_jsonl(out / "generations.jsonl")
        self.assertFalse(any("is_answerable" in row or "gold_answer" in row for row in generated))
        self.lock("answer_key_120.jsonl", list(reversed(self.key)))
        run(metrics)
        score = bm25.latest(out / "score_runs", "summary.json")
        saved = (score / "summary.json").read_bytes()
        summary = json.loads(saved)["overall"]
        self.assertEqual([s["model"] for s in summary], ["a", "b"])
        for row in summary:
            for field in ("correct_refusals", "false_refusals", "answerable_exact_matches",
                          "both_decisions_correct_pairs", "unanswerable_non_refusals"):
                self.assertEqual(row[field], 1)
        run(metrics)
        self.assertEqual(len(list((out / "score_runs").glob("*/summary.json"))), 2)
        self.assertEqual((score / "summary.json").read_bytes(), saved)

    def test_partial_run_and_invalid_key_cannot_receive_a_score(self):
        folder = self.prepare()
        run(generation, "--limit", "3", "--sleep", "0")
        self.lock("answer_key_120.jsonl", self.key)
        with self.assertRaisesRegex(ValueError, "missing generations"):
            run(metrics)
        self.key[0]["is_answerable"] = False
        self.lock("answer_key_120.jsonl", self.key)
        with self.assertRaisesRegex(ValueError, "one answerable"):
            run(metrics)
        self.assertFalse(list(folder.rglob("score_runs")))

    def test_changed_question_file_or_leaked_labels_fail_closed(self):
        self.questions[0]["is_answerable"] = False
        save(bm25.PAIRS / "questions_120.jsonl", self.questions)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            bm25.load_inputs("refusal")
        self.lock("questions_120.jsonl", self.questions)
        with self.assertRaisesRegex(ValueError, "blind"):
            bm25.load_inputs("refusal")

    def test_changed_prompt_or_failed_request_cannot_be_a_correct_refusal(self):
        folder = self.prepare()
        self.lock("answer_key_120.jsonl", self.key)
        self.chat.side_effect = RuntimeError("offline")
        run(generation, "--sleep", "0", "--retries", "0")
        with self.assertRaisesRegex(ValueError, "generation failed"):
            run(metrics)
        path = folder / "e2e_inputs.jsonl"
        items = builder.load_jsonl(path)
        items[0]["prompt"] = "stale"
        save(path, items)
        with self.assertRaisesRegex(ValueError, "changed blind inputs"):
            run(generation, "--dry-run")

    def test_timestamp_collision_cannot_append_to_previous_generation(self):
        folder = self.prepare()
        with patch.object(generation, "datetime") as clock:
            clock.now.return_value.strftime.return_value = "same"
            run(generation, "--sleep", "0")
            file = folder / "generation_runs" / "same" / "generations.jsonl"
            before = file.read_bytes()
            with self.assertRaises(FileExistsError):
                run(generation, "--sleep", "0")
        self.assertEqual(file.read_bytes(), before)
        self.assertEqual(self.chat.call_count, 4)

    def test_wrong_task_or_stale_ranking_rejected(self):
        bm25.main(["--task", "refusal"])
        run(dense, "--models", "offline")
        out = report.latest_run("refusal")
        with self.assertRaisesRegex(ValueError, "Different task"):
            report.check_run(out, "dense", "retrieval", {}, 4)
        file = out / "offline_year_topk.jsonl"
        save(file, builder.load_jsonl(file)[:-1])
        with self.assertRaisesRegex(ValueError, "missing"):
            run(hybrid)
        with self.assertRaisesRegex(ValueError, "missing"):
            run(builder, "--dense-results", str(file))

    def test_default_hybrid_preserves_complete_group_scoring(self):
        q = dict(self.questions[0], question_type="fact", is_answerable=True, answer="42%",
                 evidence_mapping_status="mapped", object_scoring_eligible=True,
                 gold_evidence_pages=[1], gold_evidence_object_ids=["0"],
                 acceptable_complete_object_id_sets=[["0"], ["11"]])
        save(bm25.BENCHMARK, [q])
        bm25.main([])
        with patch("sys.argv", ["dense", "--models", "offline"]), patch.object(
            dense, "similarity_scores", return_value=(np.arange(24)[None, :], {})
        ):
            dense.main()
        with patch("sys.argv", ["hybrid"]):
            hybrid.main()
        out = bm25.latest(hybrid.RUNS, "hybrid_summary.json")
        row = builder.load_jsonl(next(out.glob("*_topk.jsonl")))[0]
        self.assertTrue(row["complete_hit_at_10"])
        self.assertEqual(row["acceptable_complete_object_id_sets"], [["0"], ["11"]])
        save(bm25.BENCHMARK, [q, {"question_id": "old", "evidence_mapping_status": "unanswerable"}])
        sparse = next(bm25.OUTPUT_ROOT.glob("*/bm25_year_topk.jsonl"))
        with patch("sys.argv", ["builder", "--bm25-results", str(sparse),
                               "--hybrid-results", str(next(out.glob("*_topk.jsonl")))]):
            args = builder.parse_args()
            self.assertEqual(args.task, "retrieval")
            files, summary = builder.build_retrieval_inputs(args)
        self.assertEqual(summary["sample_questions"], 1)
        self.assertEqual({r["question_id"] for r in files["e2e_inputs.jsonl"]}, {"q0"})


if __name__ == "__main__":
    unittest.main()

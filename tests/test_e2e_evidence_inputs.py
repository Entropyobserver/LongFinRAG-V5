import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "10_end_to_end"


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


builder = load("01_build_e2e_inputs")
judge = load("04_run_e2e_judge")


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.corpus = {
            str(i): {"object_id": str(i), "document_id": "report", "page": i, "object_type": "paragraph",
                     "text": f"Text for row {i}."}
            for i in range(1, 8)
        }
        self.corpus["1"]["text"] = "body " * 300 + "KEY FACT"
        self.question = {
            "question_id": "q1", "document_id": "report", "question_type": "multi_hop", "report_year": 2020,
            "is_answerable": True, "question": "Which two facts?", "answer": "Both facts.",
            "evidence_mapping_status": "mapped", "gold_evidence_object_ids": [str(i) for i in range(1, 7)],
            "gold_evidence_pages": list(range(1, 7)),
            "acceptable_complete_object_id_sets": [[str(i) for i in range(1, 7)]],
        }

    def test_retrieval_uses_original_text_and_not_the_gold_mapping(self):
        ranking = {"question_id": "q1", "top_k": [{"object_id": "7", "text": "wrong preview"},
                                                  {"object_id": "1", "text": "short preview"}]}
        rows = builder.prepare_question(self.question, self.corpus, {"bm25_year_rag": {"q1": ranking}}, 9000, None)
        rag = next(row for row in rows if row["setting"] == "bm25_year_rag")
        self.assertEqual([ev["object_id"] for ev in rag["provided_evidence"]], ["7", "1"])
        self.assertIn("KEY FACT", rag["prompt"])
        self.assertNotIn("preview", rag["prompt"])

    def test_default_budget_preserves_long_evidence_through_judge(self):
        with patch("sys.argv", ["builder", "--audit-oracle"]):
            budget = builder.parse_args().max_evidence_chars
        self.assertEqual(budget, 10_000)
        self.corpus["6"]["text"] = "detail " * 900 + "FINAL FACT"
        oracle = builder.prepare_question(self.question, self.corpus, {}, budget, None)[-1]
        context = judge.evidence_text(oracle)
        self.assertGreater(len(context), 6_000)
        self.assertLessEqual(len(context), budget)
        self.assertTrue(context.endswith("FINAL FACT"))
        self.assertEqual(oracle["omitted_evidence"], [])

    def test_explicit_smaller_budget_reports_missing_evidence(self):
        with patch("sys.argv", ["builder", "--audit-oracle", "--max-evidence-chars", "6000"]):
            budget = builder.parse_args().max_evidence_chars
        self.assertEqual(budget, 6_000)
        self.corpus["6"]["text"] = "detail " * 900 + "FINAL FACT"
        audit = builder.audit_oracle([self.question], self.corpus, budget)[0]
        self.assertFalse(audit["complete"])
        omitted = audit["groups"][0]["omitted_evidence"]
        self.assertEqual([(e["object_id"], e["reason"]) for e in omitted], [("6", "character_budget")])

    def test_full_oracle_includes_sixth_item(self):
        audit = builder.audit_oracle([self.question], self.corpus, 9000)[0]
        self.assertTrue(audit["complete"])
        self.assertEqual(audit["groups"][0]["included_object_ids"], list(map(str, range(1, 7))))

    def test_oracle_alternatives_are_not_mixed(self):
        self.question["acceptable_complete_object_id_sets"].append(["6"])
        rows = builder.prepare_question(self.question, self.corpus, {}, 200, None)
        oracle = rows[-1]
        self.assertEqual(oracle["setting"], "oracle_evidence")
        self.assertEqual([ev["object_id"] for ev in oracle["provided_evidence"]], ["6"])

    def test_over_budget_is_reported_without_any_partial_paragraph(self):
        evidence = builder.evidence_from_ids(["1", "2", "3"], self.corpus, "test")
        packed = builder.pack_evidence(evidence, 96)
        self.assertEqual(packed["omitted_evidence"][0]["object_id"], "1")
        self.assertEqual(packed["omitted_evidence"][0]["reason"], "character_budget")
        self.assertNotIn("body", packed["evidence_context"])
        self.assertIn("Text for row 2.", packed["evidence_context"])
        self.assertLessEqual(len(packed["evidence_context"]), 96)

    def test_budget_counts_separators_and_exact_boundary(self):
        evidence = builder.evidence_from_ids(["2", "3"], self.corpus, "test")
        size = len("\n\n".join(map(builder.render_block, evidence)))
        self.assertTrue(builder.pack_evidence(evidence, size)["all_candidates_included"])
        self.assertFalse(builder.pack_evidence(evidence, size - 1)["all_candidates_included"])

    def test_explicit_rank_cap_only_affects_retrieved_setting(self):
        ranking = {"top_k": [{"object_id": "6"}, {"object_id": "7"}]}
        rows = builder.prepare_question(self.question, self.corpus, {"bm25_year_rag": {"q1": ranking}}, 9000, 1)
        self.assertEqual(rows[1]["omitted_evidence"][0]["reason"], "rank_limit")
        self.assertEqual(len(rows[2]["provided_evidence"]), 6)

    def test_bad_evidence_ids_or_wrong_page_fail(self):
        for hits in ([{"object_id": "missing"}], [{"object_id": "1", "page": 2}],
                     [{"object_id": "1"}, {"object_id": "1"}]):
            with self.subTest(hits=hits), self.assertRaises(ValueError):
                builder.evidence_from_retrieval(self.question, {"top_k": hits}, self.corpus, "test")

    def test_old_question_or_gold_metadata_fails(self):
        for stale in ({"question": "Old question"}, {"gold_evidence_pages": [99]}):
            with self.subTest(stale=stale), self.assertRaisesRegex(ValueError, "different"):
                builder.evidence_from_retrieval(self.question, {"top_k": [], **stale}, self.corpus, "test")

    def test_missing_ranking_is_not_silently_an_empty_result(self):
        with self.assertRaisesRegex(ValueError, "missing retrieval row"):
            builder.prepare_question(self.question, self.corpus, {"bm25_year_rag": {}}, 9000, None)

    def test_unfit_oracle_is_reported_in_audit_and_blocked_for_qa(self):
        self.assertFalse(builder.audit_oracle([self.question], self.corpus, 100)[0]["complete"])
        with self.assertRaisesRegex(ValueError, "no complete marked evidence group fits"):
            builder.prepare_question(self.question, self.corpus, {}, 100, None)

    def test_pdf_only_excluded_and_refusal_has_no_gold_text(self):
        pdf = {**self.question, "evidence_mapping_status": "page_only"}
        with self.assertRaisesRegex(ValueError, "PDF-only"):
            builder.prepare_question(pdf, self.corpus, {}, 9000, None)
        refusal = {**self.question, "evidence_mapping_status": "unanswerable", "is_answerable": False,
                   "gold_evidence_object_ids": [], "gold_evidence_pages": []}
        rows = builder.prepare_question(refusal, self.corpus, {}, 9000, None)
        self.assertEqual(rows[-1]["provided_evidence"], [])

    def test_judge_uses_actual_context_even_for_legacy_rows(self):
        oracle = builder.prepare_question(self.question, self.corpus, {}, 9000, None)[-1]
        self.assertEqual(judge.evidence_text(oracle), oracle["evidence_context"])
        legacy = dict(oracle)
        del legacy["evidence_context"]
        legacy["provided_evidence"] = [{"text": "NOT IN PROMPT"}]
        self.assertEqual(judge.evidence_text(legacy), oracle["evidence_context"])
        with self.assertRaisesRegex(ValueError, "would hide evidence"):
            judge.evidence_text(oracle, 100)
        with self.assertRaisesRegex(ValueError, "differs from the actual prompt"):
            judge.evidence_text({**oracle, "evidence_context": "incorrect"})

    def test_judge_does_not_pair_new_input_with_old_generation(self):
        oracle = builder.prepare_question(self.question, self.corpus, {}, 9000, None)[-1]
        generation = {"generated_answer": "dummy", "prompt_version": oracle["prompt_version"], "prompt": "old prompt"}
        with self.assertRaisesRegex(ValueError, "different prompt"):
            judge.build_prompt("q1", {"oracle_evidence": oracle}, {oracle["input_id"]: generation}, None)
        generation["prompt"] = oracle["prompt"]
        prompt, _ = judge.build_prompt("q1", {"oracle_evidence": oracle}, {oracle["input_id"]: generation}, None)
        self.assertIn("KEY FACT", prompt)
        self.assertIn("Text for row 6.", prompt)


if __name__ == "__main__":
    unittest.main()

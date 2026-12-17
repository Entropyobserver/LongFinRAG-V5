import csv
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tokenizers import Tokenizer, models


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/03_chunking/01_evaluate_chunking.py"
spec = importlib.util.spec_from_file_location("chunking", SCRIPT)
chunking = importlib.util.module_from_spec(spec)
spec.loader.exec_module(chunking)
bm25 = chunking.bm25


def unit(oid, page=1, doc="annual"):
    return {"object_id": oid, "document_id": doc, "report_year": 2020 if doc == "annual" else 2021,
            "page": page, "text": f"Report paragraph {oid}"}


def question():
    return {
        "question_id": "q1", "question": "petroleum", "question_type": "multi_hop_cross_section",
        "document_id": "annual", "report_year": 2020, "is_answerable": True,
        "object_scoring_eligible": True, "evidence_mapping_status": "mapped",
        "gold_evidence_object_ids": ["a", "b"], "gold_evidence_pages": [1, 2],
        "acceptable_complete_object_id_sets": [["a", "b"], ["c", "d"]],
    }


class ChunkTests(unittest.TestCase):
    def test_windows_respect_document_page_gaps_and_numeric_block_order(self):
        rows = [unit(f"r_p001_b{i}") for i in range(10, 0, -1)]
        rows += [unit("gap", 3), unit("near", 4), unit("other", 1, "other")]
        pages = chunking.BUILDERS["page_window_3"](rows)
        self.assertEqual(pages[0]["pages"], [1])
        self.assertEqual(pages[0]["member_object_ids"][-1], "r_p001_b10")
        self.assertEqual(pages[1]["member_object_ids"], ["gap", "near"])
        windows = chunking.build_object_window_chunks(rows)
        self.assertEqual([w["member_count"] for w in windows], [8, 6, 1])
        self.assertEqual(windows[0]["member_object_ids"][-2:], windows[1]["member_object_ids"][:2])
        self.assertEqual(windows[-1]["member_object_ids"], ["other"])

    def score(self, *groups):
        pages = {"a": 1, "b": 2, "c": 3, "d": 4}
        members = {oid: [oid] for oid in pages}
        hits = [{"chunk_id": ids[0], "document_id": "annual", "member_object_ids": ids,
                 "pages": [pages.get(oid, 1) for oid in ids]} for ids in groups]
        return chunking.score(question(), "page_bm25", hits, pages, members)

    def test_complete_alternative_can_span_chunks_but_not_mix_groups(self):
        partial = self.score(["a", "c"], ["a"])
        self.assertFalse(partial["complete_hit_at_10"])
        self.assertEqual(partial["any_rank"], 1)
        self.assertFalse(self.score(["unrelated"])["complete_hit_at_10"])
        row = self.score(["c"], ["c", "d"])
        self.assertEqual(row["matched_object_ids"], ["c", "d"])
        self.assertEqual(row["complete_rank"], 2)
        self.assertEqual(row["complete_page_rank"], 2)

    def test_top_ten_counts_chunks_not_individual_objects(self):
        first = ["x"] * 12 + ["a"]
        self.assertTrue(self.score(first, *([["x"]] * 8), ["b"])["complete_hit_at_10"])
        self.assertFalse(self.score(first, *([["x"]] * 9), ["b"])["complete_hit_at_10"])

    def test_wrong_report_does_not_count_even_on_the_same_page(self):
        hits = [{"document_id": "other", "pages": [1]}, {"document_id": "annual", "pages": [2]}]
        self.assertEqual(chunking.coverage(hits, [[1, 2]], "pages", "annual"), (2, 0, []))


class BudgetTests(unittest.TestCase):
    @staticmethod
    def chunk(*oids, doc="annual"):
        return {"document_id": doc, "member_object_ids": oids}

    def test_exact_limit_and_partial_page(self):
        hits = [self.chunk("a", "b", "tail")]
        scores = chunking.budget_scores(question(), hits, {"a": 2048, "b": 2047, "tail": 4096}, 1)
        small, medium, large = (scores[str(b)] for b in (2048, 4096, 8192))
        self.assertEqual(small["included_object_ids"], ["a"])
        self.assertFalse(small["complete_hit"])
        self.assertEqual(medium["tokens_used"], 4096)
        self.assertEqual(medium["matched_object_ids"], ["a", "b"])
        self.assertEqual(large["next_object_id"], "tail")  # The separator would cost token 8193.
        self.assertEqual(large["tokens_used"], 4096)

    def test_overlap_is_free_but_wrong_report_spends_budget_and_groups_cannot_mix(self):
        hits = [self.chunk("x", doc="other"), self.chunk("a", "c"), self.chunk("c", "d")]
        scores = chunking.budget_scores(question(), hits, {"x": 2046, "a": 1024, "c": 1024, "d": 4095}, 1)
        self.assertEqual(scores["2048"]["included_object_ids"], ["x"])
        self.assertEqual(scores["4096"]["included_object_ids"], ["x", "a", "c"])
        self.assertFalse(scores["4096"]["complete_hit"])
        self.assertEqual(scores["8192"]["tokens_used"], 8192)
        self.assertEqual(scores["8192"]["matched_object_ids"], ["c", "d"])

    def test_oversized_first_object_cannot_be_skipped_to_get_gold(self):
        hits = [self.chunk("long"), self.chunk("a", "b")]
        scores = chunking.budget_scores(question(), hits, {"long": 8193, "a": 1, "b": 1}, 1)
        for result in scores.values():
            self.assertEqual(result["tokens_used"], 0)
            self.assertFalse(result["complete_hit"])
            self.assertEqual(result["next_object_id"], "long")

    def test_budget_can_use_evidence_after_rank_ten_without_changing_top_ten(self):
        ids = ["a", *map(str, range(9)), "b"]
        chunks = chunking.build_object_chunks([unit(oid) for oid in ids])
        q = dict(question(), acceptable_complete_object_id_sets=[["a", "b"]])
        with patch.object(chunking.BM25Okapi, "get_scores", return_value=list(range(11, 0, -1))):
            row, = chunking.run_bm25(chunks, [q], "object_bm25", dict.fromkeys(ids, 1), dict.fromkeys(ids, 1), 1)
        self.assertEqual(len(row["top_k"]), 10)
        self.assertFalse(row["complete_hit_at_10"])
        result = row["token_budgets"]["2048"]
        self.assertTrue(result["complete_hit"])
        self.assertEqual(result["last_chunk_rank"], 11)
        self.assertEqual(result["tokens_used"], 21)


class ChunkRunTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.out = root / "runs"
        # A tiny local tokenizer: one token per character, no downloads or model weights.
        self.tokenizer = root / "tokenizer.json"
        tokenizer = Tokenizer(models.BPE(vocab={"?": 0}, merges=[], unk_token="?"))
        tokenizer.enable_truncation(max_length=5)
        tokenizer.save(str(self.tokenizer))
        self.cache = self.enterContext(patch.object(chunking, "try_to_load_from_cache",
                                                    return_value=str(self.tokenizer)))
        self.enterContext(patch.object(chunking, "OUTPUT_ROOT", self.out))
        self.enterContext(patch("builtins.print"))
        self.clock = self.enterContext(patch.object(chunking, "datetime"))
        self.clock.now.return_value.strftime.return_value = "first"
        counts = {"mapped": 1, "page_only": 1, "paired_answerable": 1, "unanswerable": 1}
        self.enterContext(patch.multiple(bm25, CORPUS=root / "units.jsonl", BENCHMARK=root / "bank.jsonl",
                                         EXPECTED_UNITS=13, EXPECTED_COUNTS=counts))
        units = [unit(name, i + 1) for i, name in enumerate("abcdefghijkl")]
        units[0]["text"] = "petroleum " + "word " * 300 + "LAST WORD"
        units.append(dict(unit("z", 1, "other"), text="petroleum"))
        bank = [question()] + [{"question_id": s, "evidence_mapping_status": s} for s in counts if s != "mapped"]
        for path, rows in [(bm25.CORPUS, units), (bm25.BENCHMARK, bank)]:
            path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def test_local_tokenizer_ignores_saved_truncation_and_missing_cache_fails_closed(self):
        costs, separator, metadata = chunking.token_costs([unit("a")], self.tokenizer)
        self.assertEqual(costs["a"], len(unit("a")["text"]))
        self.assertEqual(separator, 2)
        self.assertEqual(metadata["sha256"], hashlib.sha256(self.tokenizer.read_bytes()).hexdigest())
        self.cache.assert_not_called()
        self.cache.return_value = None
        with self.assertRaisesRegex(FileNotFoundError, "tokenizer-json"):
            chunking.main([])
        self.assertFalse(self.out.exists())

    def test_default_run_uses_only_mapped_questions_and_both_scopes(self):
        chunking.main([])
        out = self.out / "first"
        summary = json.loads((out / "chunking_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["text_questions"], 1)
        self.assertEqual(summary["accepted_evidence_groups"], 2)
        self.assertEqual(len(summary["overall"]), 8)
        self.assertEqual(summary["token_budgets"], [2048, 4096, 8192])
        self.assertEqual(len(summary["budget_results"]), 24)
        with (out / "chunking_token_budgets.csv").open(encoding="utf-8") as handle:
            budgets = list(csv.DictReader(handle))
        self.assertEqual(len(budgets), 24)
        self.assertEqual({(r["strategy"], r["scope"], int(r["token_budget"])) for r in budgets},
                         {(s, mode, budget) for s in chunking.BUILDERS for mode in ("year", "unrestricted")
                          for budget in (2048, 4096, 8192)})
        for item in budgets:
            row = json.loads((out / (item["method"] + "_topk.jsonl")).read_text(encoding="utf-8"))
            result = row["token_budgets"][item["token_budget"]]
            self.assertLessEqual(result["tokens_used"], int(item["token_budget"]))
            self.assertEqual(int(item["complete_hits"]), int(result["complete_hit"]))
            self.assertEqual(float(item["avg_tokens_used"]), result["tokens_used"])
        self.assertEqual(len(list(out.glob("*_topk.jsonl"))), 8)
        with (out / "chunking_multihop_metrics.csv").open(encoding="utf-8") as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 8)
        units, questions, sources = bm25.load_inputs()
        self.assertEqual(sources, summary["sources"])
        for method in ["bm25", "bm25_year"]:
            row = json.loads((out / f"object_{method}_topk.jsonl").read_text(encoding="utf-8"))
            ref = bm25.run_bm25(units, questions, method)[0]
            self.assertEqual([h["chunk_id"] for h in row["top_k"]], [h["object_id"] for h in ref["top_k"]])
            self.assertEqual(row["complete_hit_at_10"], ref["complete_hit_at_10"])
            self.assertEqual(any(h["document_id"] == "other" for h in row["top_k"]), method == "bm25")
        page = json.loads((out / "page_bm25_year_topk.jsonl").read_text(encoding="utf-8"))
        self.assertTrue(any(hit["text"].endswith("LAST WORD") for hit in page["top_k"]))

    def test_selected_scope_and_strategy_never_overwrite_an_earlier_run(self):
        args = ["--setting", "unrestricted", "--strategies", "page"]
        chunking.main(args)
        first = self.out / "first"
        saved = {p.name: p.read_bytes() for p in first.iterdir()}
        self.assertEqual(list(first.glob("*_topk.jsonl")), [first / "page_bm25_topk.jsonl"])
        with (first / "chunking_token_budgets.csv").open(encoding="utf-8") as handle:
            self.assertEqual([r["method"] for r in csv.DictReader(handle)], ["page_bm25"] * 3)
        with self.assertRaises(FileExistsError):
            chunking.main(args)
        self.clock.now.return_value.strftime.return_value = "second"
        chunking.main(["--setting", "year", "--strategies", "page"])
        self.assertTrue((self.out / "second/page_bm25_year_topk.jsonl").is_file())
        self.assertEqual(saved, {p.name: p.read_bytes() for p in first.iterdir()})

    def test_broken_input_and_interrupted_run_do_not_publish_summary(self):
        with patch.object(bm25, "EXPECTED_UNITS", 100):
            with self.assertRaisesRegex(ValueError, "Unexpected inputs"):
                chunking.main([])
        self.assertFalse(self.out.exists())
        with patch.object(bm25, "write_topk", side_effect=OSError("interrupted")):
            with self.assertRaisesRegex(OSError, "interrupted"):
                chunking.main([])
        self.assertFalse((self.out / "first/chunking_summary.json").exists())


if __name__ == "__main__":
    unittest.main()

"""Synthetic, offline regression tests for V5 complete-evidence paired tests."""

import csv
import json
import sys
import tempfile
import unittest
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
sig = import_module("09_significance.01_significance_tests")


class PairedTests(unittest.TestCase):
    def test_exact_p_direction_and_ties(self):
        same = sig.paired({1}, {1}, 3)
        self.assertEqual((same["mcnemar_p"], same["ci_low"], same["ci_high"]), (1, 0, 0))
        left, right = {0, 1}, set(range(1, 9))
        r = sig.paired(left, right, 10)
        self.assertEqual((r["lost"], r["gained"], r["delta_b_minus_a"]), (1, 7, 0.6))
        self.assertAlmostEqual(r["mcnemar_p"], 18 / 256)
        self.assertEqual(r, sig.paired(left, right, 10))

    def test_like_for_like_and_correction(self):
        scores = {(metric, scope, name): set() for metric in
                  ("chunk_top10", "tokens_2048", "tokens_4096", "tokens_8192")
                  for scope in ("global", "report") for name in sig.chunking.BUILDERS}
        scores["tokens_4096", "global", "page"] = set(range(7))
        tests = sig.comparisons(scores, 10)
        self.assertEqual(len(tests), 48 + 16)
        for t in tests:
            self.assertNotEqual(t["method_a"] == t["method_b"], t["scope_a"] == t["scope_b"])
            self.assertEqual(t["family_size"], 48 if t["family"] == "chunking" else 16)
            self.assertFalse(t["significant"])
        row = next(t for t in tests if t["family"] == "chunking" and t["gained"] == 7)
        self.assertEqual(row["metric"], "tokens_4096")
        self.assertAlmostEqual(row["p_bonferroni"], 0.75)


class RankingTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.corpus = [dict(object_id=str(i), document_id="report", page=i+1,
                            text=f"evidence {i}", report_year=2020) for i in range(13)]
        self.chunks = sig.chunking.build_object_chunks(self.corpus)
        self.costs = {u["object_id"]: 350 for u in self.corpus}
        self.q = dict(question_id="q", document_id="report", question="Which?", report_year=2020,
                      question_type="multi", gold_evidence_pages=[1, 2],
                      gold_evidence_object_ids=["0", "12"],
                      acceptable_complete_object_id_sets=[["0", "12"], ["3", "10"]])
        self.sources = {"benchmark": {"sha256": "q"}, "corpus": {"sha256": "c"}}
        self.enterContext(patch.object(sig.bm25, "load_inputs", return_value=(self.corpus, [self.q], self.sources)))
        self.enterContext(patch.object(sig, "RUNS", self.root / "output"))
        self.row = dict(top_k=[dict(c, rank=i+1) for i, c in enumerate(self.chunks[:10])],
                        token_budgets=sig.chunking.budget_scores(self.q, self.chunks, self.costs, 1))

    def score(self):
        return sig.chunk_scores(self.row, self.q, {c["chunk_id"]: c for c in self.chunks},
                                self.costs, 1, set(self.costs))

    def test_budget_can_reach_beyond_top_ten_and_complete_alternative(self):
        self.row["token_budgets"]["2048"]["complete_hit"] = True
        self.row["token_budgets"]["4096"]["complete_hit"] = False
        self.assertEqual(self.score(), {"chunk_top10": False, "tokens_2048": False,
                                       "tokens_4096": True, "tokens_8192": True})

    def test_budget_integrity(self):
        pack = self.row["token_budgets"]["2048"]
        for changes in (dict(tokens_used=2049), dict(next_object_id="6"),
                        dict(included_object_ids=["0", "0"]), dict(included_object_ids=["4", "3", "2", "1", "0"])):
            with patch.dict(pack, changes), self.assertRaises(ValueError):
                self.score()
        self.row["top_k"][0]["member_object_ids"] = ["0", "12"]
        with self.assertRaisesRegex(ValueError, "invalid chunk"):
            self.score()

    def test_frozen_query_set_and_timestamped_results(self):
        files = []
        for method in ("bm25", "dense"):
            run = self.root / method
            run.mkdir()
            rows = [sig.bm25.scored_row(self.q, method, [dict(u, rank=i+1) for i, u in enumerate(self.corpus[:10])])]
            sig.bm25.write_topk(run, method, rows)
            sig.bm25.write_summary(run, method, "retrieval", {method: rows},
                                   {method: {"scope": "global"}}, self.sources, len(self.corpus))
            files.append(str(run / f"{method}_topk.jsonl"))
        args = ["--rankings-only", "--inputs", *files]
        a, b = sig.main(args), sig.main(args)
        self.assertNotEqual(a, b)
        self.assertEqual((a / "significance_tests.csv").read_bytes(), (b / "significance_tests.csv").read_bytes())
        with (a / "significance_tests.csv").open(newline="") as stream:
            self.assertEqual(next(csv.DictReader(stream))["family"], "retrievers")
        with patch.dict(self.sources["benchmark"], sha256="wrong"), self.assertRaises(ValueError):
            sig.main(args)
        Path(files[0]).write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "missing"):
            sig.main(args)
        self.assertEqual(len(list(sig.RUNS.iterdir())), 2)

"""Exercise the actual Bash runner with fake Slurm, Python and cleanup commands."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


RUNNER = Path("scripts/05_dense/03_run_pelle.sh")
BASH = shutil.which("bash")
if os.name == "nt":
    git = shutil.which("git")
    BASH = Path(git).parents[1] / "bin/bash.exe" if git else None

STUBS = r"""
export SLURM_SUBMIT_DIR="$PWD" SLURM_JOB_ID=456 SNIC_TMP="$PWD/job scratch"
export DENSE_PYTHON=fake_python DENSE_ACCOUNT=test-project
sbatch() {
    echo "$*" >> jobs
    echo "$(wc -l < jobs);pelle"
}
fake_python() {
    case "$1" in
        -) return 0 ;;
        -c) printf '%040d\n' 1; return 0 ;;
    esac
    [[ "$HF_HOME" == "$SNIC_TMP"/longfinrag-456.* && -d "$HF_HOME" ]] || exit 5
    [[ "$HF_HUB_CACHE" == "$HF_HOME/hub" && "$SENTENCE_TRANSFORMERS_HOME" == "$HF_HUB_CACHE" ]] || exit 6
    echo "RUN $HF_HOME $*"
    if [[ -n "${FAIL_TASK:-}" && "$*" == *"--task $FAIL_TASK"* ]]; then return 7; fi
}
rm() {
    [[ "$#" == 3 && "$1" == -rf && "$2" == -- && "$3" == "$HF_HOME" ]] || exit 8
    echo "CLEAN $3"
}
source "$0"
"""


@unittest.skipUnless(BASH and Path(BASH).is_file(), "Requires Bash")
class PelleTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.root / RUNNER.parent).mkdir(parents=True)
        (self.root / "job scratch").mkdir()
        shutil.copyfile(Path(__file__).resolve().parents[2] / RUNNER, self.root / RUNNER)

    def invoke(self, *args, fail="", code=0):
        result = subprocess.run(
            [str(BASH), "--noprofile", "--norc", "-c", STUBS, RUNNER.as_posix(), *args],
            cwd=self.root, env=dict(os.environ, FAIL_TASK=fail, BASH_ENV=""),
            text=True, capture_output=True, timeout=30,
        )
        self.assertEqual(result.returncode, code, result.stderr + result.stdout)
        return result.stdout

    def test_default_is_preview_and_invalid_input_submits_nothing(self):
        self.assertEqual(self.invoke().count("batch "), 7)
        self.invoke("check")
        self.invoke("submit", "e5", "unknown", code=2)
        self.assertFalse((self.root / "jobs").exists())

    def test_serial_dependencies_and_gpus(self):
        self.invoke("submit")
        jobs = (self.root / "jobs").read_text().splitlines()
        self.assertEqual(len(jobs), 7)
        self.assertNotIn("--dependency", jobs[0])
        for i, job in enumerate(jobs):
            self.assertIn("-A test-project", job)
            self.assertIn("--gpus=h100:1" if i == 6 else "--gpus=l40s:1", job)
            if i:
                self.assertIn(f"--dependency=afterok:{i} --kill-on-invalid-dep=yes", job)
        self.assertTrue(jobs[-1].endswith("worker harrier"))

    def test_both_tasks_then_clean_only_private_cache(self):
        output = self.invoke("worker", "harrier")
        runs = [line for line in output.splitlines() if line.startswith("RUN ")]
        self.assertEqual(len(runs), 2)
        for line in runs:
            self.assertIn("--models microsoft/harrier-oss-v1-27b --revision", line)
            self.assertIn("--bf16 --verify", line)
        self.assertTrue(runs[0].endswith("--task retrieval"))
        self.assertTrue(runs[1].endswith("--task refusal --offline"))
        self.assertEqual(runs[0].split(" -u ")[0], runs[1].split(" -u ")[0])
        self.assertGreater(output.index("CLEAN "), output.index(runs[1]))

    def test_failure_stops_worker(self):
        for task in ("retrieval", "refusal"):
            output = self.invoke("worker", "e5", fail=task, code=7)
            self.assertNotIn("CLEAN ", output)
            self.assertEqual(output.count("RUN "), 1 if task == "retrieval" else 2)

    def test_optional_workers_are_separate_from_dense(self):
        output = self.invoke("worker", "pdf8")
        self.assertIn("01_evaluate_pdf_qa.py --run --model Qwen/Qwen3-VL-8B-Instruct", output)
        self.assertNotIn("01_evaluate_dense", output)
        self.assertIn("CLEAN ", output)
        with patch.dict(os.environ, RERANK_INPUT="hybrid/a_topk.jsonl", RERANK_TASK="refusal"):
            output = self.invoke("worker", "bge-rerank")
        self.assertIn("--task refusal --inputs hybrid/a_topk.jsonl", output)
        self.assertIn("--reranker-model BAAI/bge-reranker-v2-m3", output)
        self.assertIn("CLEAN ", output)

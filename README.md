# LongFinRAG

LongFinRAG evaluates evidence retrieval and question answering across 15 English
Equinor/Statoil annual reports (2010-2024). This repository includes the V5
benchmark, reconstruction metadata, experiment scripts and offline tests.
See [VERSION](VERSION) for the frozen benchmark and code revision.

| Track | Questions | What is evaluated |
| --- | ---: | --- |
| Text | 600 | Complete evidence retrieval over 45,492 passages |
| PDF | 60 | Reading the same known pages as text and images |
| Paired | 120 | Answering when supported and abstaining otherwise |

**Start here:** [reconstruct inputs](#reproduce-the-inputs) from verified reports,
or [use the private data on Pelle](#pelle) if you have the data-only archive.
Run commands from the repository root. Do not commit the corpus, reports,
page assets, API keys, generated outputs, logs or model caches.

## Inputs and scoring

The scoring master is in `results/02_eval_corpus/04_build_release/20261213_780_v5/`.
Its manifest retains the frozen input hashes but excludes internal audit excerpts.
All pages are one-based PDF pages. The 780 questions are not a single accuracy metric.

| Track | Input | Evaluation |
| --- | --- | --- |
| 600 text questions | `eval_questions_780.jsonl`, mapped only | Top 10 contains every object in any one accepted evidence group (612 groups). Reference pages alone never count. |
| 60 PDF questions | same master, page_only | Known-page text/image comparison. Select pdf8 or pdf32 explicitly. |
| 120 paired questions | `refusal_120/20261213_v3/questions_120.jsonl` | 60 matched pairs. Use the specified report; unrestricted rankings are diagnostic only. Score only after generation with `answer_key_120.jsonl`. |

Never send the labeled master or the key as model input. Keep complete-evidence retrieval,
answer correctness and refusal performance separate. No released score is implied by a successful check.

## Reproduce the inputs

From the unpacked project root, check `sha256sum -c SHA256SUMS`. The checksums cover
the shared source files, tests, annotations and reconstruction metadata. The separate
corpus SHA-256 is in the benchmark manifest. Do not reformat the JSONL files.

Use Python 3.10+ (3.11+ for the tests). Install a compatible PyTorch build for your
hardware and the packages in `requirements.txt` in a dedicated environment. On a
preconfigured cluster do not replace the existing CUDA stack. These requirements
target six dense models, the rerankers and the page comparison, not Nemotron.

1. With the private input, run only the final command below. It checks the existing corpus without replacing it.
2. With the public files, put the 15 reports listed in `manifests/source_manifest.csv`
   in `data/reports/en/` and verify them first. To fetch missing reports from the
   publisher, omit `--verify-only`. Reconstruction uses PyMuPDF 1.28.0.

```bash
python scripts/release/02_download_and_verify_reports.py --verify-only
python scripts/release/v5/restore_corpus.py
```

The index in `manifests/corpus_index.jsonl` contains the retained IDs, page and block
coordinates, source order and formatting choices, not report text. This replays the
frozen selection, not the selection heuristics or human review. Only an exact hash
match can create `results/02_eval_corpus/04_build_release/20261212_v1/eval_corpus.jsonl`.
A changed source PDF or different extraction output is an error.

## Run the same code

| Script under scripts/ | Role |
| --- | --- |
| 03_chunking/01_evaluate_chunking.py | BM25 segmentation study. Pass `--tokenizer-json` for Qwen3-Embedding-0.6B if not cached. |
| 04_bm25/01_evaluate_bm25.py | Standalone BM25 rankings, frozen data loader and common scoring rule. |
| 05_dense/01_evaluate_dense.py | Dense search, both scopes by default. Local example: `--models intfloat/e5-large-v2 --verify`. |
| 05_dense/02_collect_dense_results.py | Recheck one run with `--run-dir`; called by `--verify`. |
| 05_dense/03_run_pelle.sh | Slurm scheduler for dense, cross-encoder and paired page jobs. |
| 06_hybrid/01_evaluate_hybrid.py | Reciprocal rank fusion. Supply matching `--bm25-run` and `--dense-run` directories; select `--setting year` or `unrestricted`. |
| 07_reranker/01_evaluate_reranker.py | Validate incoming rankings and re-score the candidate texts with a cross-encoder. |
| 08_error_analysis/01, 02 | Audit saved V5 object rankings and select reproducible review cases. |
| 09_significance/01_significance_tests.py | Paired significance of complete-evidence recall on the same 600 text questions. |
| 10_end_to_end/01, 02, 03, 04 | Optional input construction, API generation, objective metrics and API judge. Use explicit input paths. Generation and judging may send material externally and incur cost. |
| 11_multimodal_visual_qa/01_evaluate_pdf_qa.py | Paired text/image evaluation on the 60 PDF questions. |

Run BM25 and dense with the same task before hybrid. The chunking study does not
produce the per-object ranking files consumed by hybrid. Use `--task refusal` for blind
rankings; the default is retrieval. Pass each model's exact run directory, not just
the most recent one. No API calls or GPU jobs are required for `python -m unittest discover -s tests -t .`.

## Retrieval error analysis

Run offline after ranking. No LLM, embedding model or index is loaded.

```bash
python scripts/08_error_analysis/01_analyze_retrieval_errors.py
python scripts/08_error_analysis/02_select_error_cases.py
```

By default 01 uses the latest completed retrieval run per method from stages 04-07.
If standalone BM25 is missing it can use the single-object Top 10 from stage 03,
not pages, windows or token budgets. For publication, pin the desired ranking files
with --inputs FILE1 FILE2 ... and pass the resulting analysis directory to 02 via
--run-dir DIR. Missing methods are not imputed. Use the same search scope for comparisons.

The denominator is 600 mapped questions per method. Assign one class in order:
complete group, partial group, right page but wrong object, adjacent page in the
same report, other page in the same report, or wrong report. Evidence pages are
derived only from accepted text IDs. These labels describe retrieval locations,
not answer quality or causal explanations. Missing rankings invalidate a run.

Under results/08_error_analysis/analysis_runs/<UTC>/, overall.csv and
by_question_type.csv give counts and complete recall. by_question.jsonl records
ranked IDs, locations and missing IDs separately for each alternative. summary.json
records the input hashes. 02 writes a new case_runs/<UTC>/ for each selection,
using up to three examples per method and error category plus up to three
disagreements per scope (seed 13). review.csv is omitted if no cases qualify.
These cases are illustrative, not a random estimate of dataset quality.

## Paired significance

After stage 03, select one completed run with both scopes, all four strategies
and all budgets. Use the same tokenizer.json as in that run (pass --tokenizer-json
if not in the local cache). The test does not retrieve or download anything.

```bash
python scripts/09_significance/01_significance_tests.py --chunking-only --chunking-run results/03_chunking/chunking_runs/RUN_ID
```

Replace RUN_ID with the saved run name. To compare object retrievers alone, use
--rankings-only --inputs FILE1 FILE2 ... with the full *_topk.jsonl paths.
Without mode flags, stage 09 uses the latest stage 03 run and available stage
04-07 retrieval rankings (latest per method). Pin inputs for formal runs.
Single-object stage 03 BM25 provides the baseline if stage 04 is absent.

Top 10 chunks and evidence budgets of 2048, 4096 and 8192 tokens are separate
endpoints. A question succeeds if the union of included objects covers one
accepted V5 group. Reference pages or a partial group do not count. The budget
stream can extend beyond rank ten. The script rechecks packed IDs and token costs;
it cannot reconstruct unsaved rank order beyond the stored Top 10.

The four strategies give six pairs per scope and endpoint (48 tests); comparing
global vs report search for each strategy and endpoint gives 16 more. Additional
object retrievers are compared within scope, and within method across scopes.
These four families are corrected separately. A redundant BM25 filtering test
is omitted when the chunking comparison already covers it.

The unit of analysis is a question, not a document. Report B minus A; gained
means only B succeeds and lost means only A succeeds. The two-sided exact McNemar
p-value with within-family Bonferroni correction determines significance at 0.05.
95% percentile bootstrap intervals are pointwise (10,000 paired question draws,
seed 13), not multiplicity-adjusted. Questions sharing a report may be correlated;
these results are not a test of generalization to other reports or companies.

Each results/09_significance/significance_runs/<UTC>/ contains significance_tests.csv
(comparisons), complete_hits.csv (rates), paired_hits.jsonl (per-question decisions)
and summary.json (input hashes and protocol). A missing or mismatched question,
input version or scope invalidates the run. No PDF or refusal questions enter.

## Reranking

The R3 hybrid output saves the deduplicated union of BM25 and dense Top 10.
Retrieval metrics use the first ten RRF hits. The reranker sees all 10-20 candidates,
not the answer or the marked evidence IDs. It reorders by cross-encoder score and
selects ten. Plain BM25, dense or older V5 runs supply only ten; in that case
complete recall at 10 cannot change, so compare complete recall at 1, 3 and 5.
Do not mix retrieval and refusal files in a run.

```bash
# Point to one checked R3 hybrid ranking. Use absolute paths on Pelle.
export RERANK_INPUT=/path/to/method_topk.jsonl
export RERANK_TASK=retrieval  # or refusal for a blind file
python scripts/07_reranker/01_evaluate_reranker.py --task "$RERANK_TASK" --inputs "$RERANK_INPUT" --check
bash scripts/05_dense/03_run_pelle.sh check mini-rerank bge-rerank
```

Change check to submit on the last line to schedule both models, or run the Python
command without --check and add --reranker-model BAAI/bge-reranker-v2-m3 locally.
Results: results/07_reranker/{reranker_runs,refusal_runs}/<UTC>. For QA, pass
--reranker-results to the input builder. The text task additionally requires the
BM25 and hybrid files. Blind rankings alone do not measure refusal accuracy.

## Known-page multimodal comparison

On the public checkout, after verifying the reports, prepare the pages once.
Skip the first line for the private bundle:

```bash
python scripts/11_multimodal_visual_qa/01_evaluate_pdf_qa.py --prepare
python scripts/11_multimodal_visual_qa/01_evaluate_pdf_qa.py --check
bash scripts/05_dense/03_run_pelle.sh check pdf8 pdf32
```

Use submit instead of check on the Bash command only when ready. The models are
Qwen3-VL-8B-Instruct and Qwen3-VL-32B-Instruct. For local GPU execution use --run
and --model on the Python script. Use matching CUDA builds of torch and torchvision.
Each model receives the same question and ordered gold pages twice: extracted page
text, then RGB renderings at 144 DPI. There are 27 distinct pages, 52 single-page
and 8 two-page questions. This is a known-page diagnostic, not visual retrieval.
It generates 120 predictions per model, separate from the 120 refusal-pair queries.
Check results/11_multimodal_visual_qa/pdf_runs/<UTC>/summary.json and paired_review.csv.
String matches are diagnostic only. Review both responses against the PDF before
reporting semantic accuracy. Keep manual decisions separate from generated output.

## Pelle

Clone this repository into your private project space, not your home directory.
Keep the optional `LongFinRAG-data-v5.tar.gz` next to the clone, not in Git.
In a fresh clone, run the following from the repository root. The archive has
no enclosing directory; do not strip a path component. Skip extraction if the
files already exist. The checks do not submit jobs.

```bash
sha256sum -c SHA256SUMS
tar -xkzf ../LongFinRAG-data-v5.tar.gz
"${DENSE_PYTHON:-python}" scripts/release/v5/restore_corpus.py
"${DENSE_PYTHON:-python}" scripts/11_multimodal_visual_qa/01_evaluate_pdf_qa.py --check
```

Only `results/02_eval_corpus/04_build_release/20261212_v1/eval_corpus.jsonl`
is needed in addition to the checkout for dense retrieval. The remaining files
in `data/v5_pdf_pages/` (27 PNGs, 27 text files and `pages.json`) are for PDF QA.
Never pass the scoring key to a generator. For optional API scripts, set keys
in the shell or an untracked .env in this repository root.

Export `DENSE_ACCOUNT` (Slurm allocation) and `DENSE_PYTHON` (absolute interpreter path)
in the submitting shell. Select these six aliases explicitly. Omitting them also selects
Nemotron, which needs a separate Transformers 5 environment.

```bash
models=(e5 bge q06 q4 q8 harrier)
bash scripts/05_dense/03_run_pelle.sh plan "${models[@]}"
bash scripts/05_dense/03_run_pelle.sh check "${models[@]}"
```

Only the submit action schedules jobs. For example, use the same six aliases above.
Workers need model hub access. Each dense job pins the model revision, runs text and blind
retrieval, rechecks both and removes only its private temporary weights. Slurm starts
the next model only after success. Logs and dense caches remain under `results/05_dense/`.
BM25 and hybrid run separately. Reranking and PDF jobs require explicit aliases.
No job automatically calls an external generation or judging API.
A preflight is not a GPU smoke test.

## Scope and license

The MIT license covers the project scripts. Original benchmark annotations and
derived metadata are intended for CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
This does not grant rights to the underlying reports or third-party wording.
Reference answers may contain quotations. Review the data terms before redistribution.

## 中文

这是论文与 Pelle 共用的 V5 实验代码。只公开干净的发布目录，不要公开私有压缩包、
年报、语料、检索输出或日志。总表含答案，不能直接交给模型。600 道文字题按完整
证据组命中评分，60 道 PDF 题单独评估，120 道配对题只用盲题文件做检索和生成。

Git 仓库包含题库和代码，不含年报正文。可从 15 份原 PDF 还原语料，也可在项目私有空间
使用单独传输的 LongFinRAG-data-v5.tar.gz。按上方 Pelle 步骤在仓库根目录解压。
向量检索只需补 eval_corpus.jsonl，页面素材只用于 PDF 实验。
Pelle 提交前设置项目号和 Python 路径。plan 只预览，check 只检查，submit 才提交。
六模型命令仅执行向量检索，不会执行混合检索、问答或评分模型。
R4 的 08 只检查 600 道文字题。01 对照已保存的排名统计，02 挑选复核案例，不重新检索。
R5 的 09 逐题比较 V5 完整证据命中。固定前 10 条与三个 Token 预算单独比较；
正式结论看配对差值和校正后的 p 值。只比较切分时用 --chunking-only，指定 --chunking-run。
重排用 mini-rerank 和 bge-rerank，指定 RERANK_INPUT 和 RERANK_TASK。
建议用 R3 的 Hybrid 文件，以便从最多 20 个候选中重选 10 个。只对原 10 条换序不能提高完整命中率@10。
PDF 题用 pdf8 或 pdf32。私有包已有 27 页图像和文字，不能公开。每个模型跑 60 道题的文字和
图像对照，共 120 条预测，不是配对拒答题。已知页码，不测检索。精确匹配不是语义正确率。

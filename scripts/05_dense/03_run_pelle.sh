#!/usr/bin/env bash
# bash scripts/05_dense/03_run_pelle.sh [plan|check|submit] [model aliases...]
set -euo pipefail
umask 077

action=${1:-plan}
if [[ "$action" == worker ]]; then
    cd "${SLURM_SUBMIT_DIR:?Missing submission directory}"
else
    cd "$(dirname "$0")/../.."
fi
script=scripts/05_dense/03_run_pelle.sh
py=${DENSE_PYTHON:-python}
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
unset PYTHONHOME PYTHONPATH

select_model() {
    gpu=l40s mem=48G precision=bf16 kind=dense
    case "$1" in
        e5)       model=intfloat/e5-large-v2;             batch=32; precision=fp16 ;;
        bge)      model=BAAI/bge-m3;                      batch=8;  precision=fp16 ;;
        q06)      model=Qwen/Qwen3-Embedding-0.6B;        batch=8 ;;
        q4)       model=Qwen/Qwen3-Embedding-4B;          batch=4 ;;
        q8)       model=Qwen/Qwen3-Embedding-8B;          batch=2 ;;
        nemotron) model=nvidia/Nemotron-3-Embed-8B-BF16;  batch=2 ;;
        harrier)  model=microsoft/harrier-oss-v1-27b;     batch=1; gpu=h100; mem=112G ;;
        mini-rerank) model=cross-encoder/ms-marco-MiniLM-L-6-v2; kind=rerank; precision=fp16; batch=16 ;;
        bge-rerank)  model=BAAI/bge-reranker-v2-m3; kind=rerank; precision=fp16; batch=4 ;;
        pdf8)     model=Qwen/Qwen3-VL-8B-Instruct; kind=pdf; batch=1 ;;
        pdf32)    model=Qwen/Qwen3-VL-32B-Instruct; kind=pdf; batch=1; gpu=h100; mem=112G ;;
        *) echo "Unknown model: $1" >&2; exit 2 ;;
    esac
}

pdf=scripts/11_multimodal_visual_qa/01_evaluate_pdf_qa.py
rerank=scripts/07_reranker/01_evaluate_reranker.py
rerank_inputs() {
    : "${RERANK_INPUT:?Set RERANK_INPUT to a completed V5 ranking file}"
    "$py" -u "$rerank" --task "${RERANK_TASK:-retrieval}" --inputs "$RERANK_INPUT" "$@"
}

if [[ "$action" == worker ]]; then
    select_model "${2:?Missing model}"
    scratch=${SNIC_TMP:-${TMPDIR:?Missing Slurm scratch directory}}
    # Never point cleanup at a shared cache, project directory or the scratch root.
    cache=$(mktemp -d -- "$scratch/longfinrag-${SLURM_JOB_ID:?Missing Slurm job ID}.XXXXXXXX")
    export HF_HOME="$cache" HF_HUB_CACHE="$cache/hub" HF_XET_CACHE="$cache/xet"
    export SENTENCE_TRANSFORMERS_HOME="$cache/hub" TORCH_HOME="$cache/torch"
    unset TRANSFORMERS_CACHE HUGGINGFACE_HUB_CACHE HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
    export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
    revision=$("$py" -c 'import sys; from huggingface_hub import HfApi; print(HfApi().model_info(sys.argv[1]).sha)' "$model")
    echo "Job $SLURM_JOB_ID: $model @ $revision"
    case "$kind" in
        dense)
            args=(scripts/05_dense/01_evaluate_dense.py --models "$model" --revision "$revision"
                  --batch-size "$batch" "--$precision" --verify)
            "$py" -u "${args[@]}" --task retrieval
            HF_HUB_OFFLINE=1 "$py" -u "${args[@]}" --task refusal --offline ;;
        rerank)
            rerank_inputs --reranker-model "$model" --revision "$revision" --batch-size "$batch" --fp16 ;;
        pdf)
            "$py" -u "$pdf" --run --model "$model" --revision "$revision" ;;
    esac
    rm -rf -- "$cache"
    echo "Results verified; removed temporary weights for $model."
    exit 0
fi

case "$action" in
    plan|check|submit) ;;
    *) echo "Use: bash $script [plan|check|submit] [e5 bge q06 q4 q8 nemotron harrier mini-rerank bge-rerank pdf8 pdf32]" >&2; exit 2 ;;
esac
models=("${@:2}")
if (( ! ${#models[@]} )); then models=(e5 bge q06 q4 q8 nemotron harrier); fi
names=()
for key in "${models[@]}"; do
    select_model "$key"
    if [[ "$action" != plan ]]; then
        case "$kind" in
            dense) names+=("$model") ;;
            rerank) rerank_inputs --check ;;
            pdf)
                "$py" -c 'from transformers import Qwen3VLForConditionalGeneration, AutoProcessor; import accelerate, torchvision'
                "$py" "$pdf" --check ;;
        esac
    fi
    echo "$key: $model | $gpu | $precision | batch $batch"
done
if [[ "$action" == plan ]]; then exit 0; fi
if [[ "$action" == submit ]]; then
    : "${DENSE_ACCOUNT:?Set DENSE_ACCOUNT to your Slurm project before submitting}"
fi

# Read-only login-node check. No model loads, package installs or network access.
"$py" - "${names[@]}" <<'PY'
import sys
from importlib import import_module
from importlib.metadata import version

for package in ("torch", "sentence-transformers", "transformers", "huggingface-hub", "numpy"):
    print(package, version(package))
sys.path.insert(0, "scripts")
dense = import_module("05_dense.01_evaluate_dense")
dense.check_model_support(sys.argv[1:])
from sentence_transformers import SentenceTransformer
for task in (("retrieval", "refusal") if sys.argv[1:] else ()):
    corpus, questions, _ = dense.report.bm25.load_inputs(task)
    print(task, len(corpus), "units,", len(questions), "questions")
PY
if [[ "$action" == check ]]; then exit 0; fi

logs=results/05_dense/logs
mkdir -p "$logs"
dependency=()
for key in "${models[@]}"; do
    select_model "$key"
    job=$(sbatch --parsable -A "$DENSE_ACCOUNT" -p gpu --gpus="$gpu:1" --mem="$mem" \
        --ntasks=1 --cpus-per-task=4 --time=24:00:00 --job-name="dense-$key" \
        --output="$logs/%x-%j.log" "${dependency[@]}" "$script" worker "$key")
    job=${job%%;*}
    [[ "$job" =~ ^[0-9]+$ ]] || { echo "Invalid Slurm job ID: $job" >&2; exit 1; }
    echo "$key: submitted $job"
    dependency=(--dependency="afterok:$job" --kill-on-invalid-dep=yes)
done

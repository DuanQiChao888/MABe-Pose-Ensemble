#!/usr/bin/env bash
# Run from a fresh directory containing data/. Example: bash train_all.sh 0 1 2 3
set -euo pipefail
umask 077
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=2
src="$(cd "$(dirname "$0")/src" && pwd)"

if (( $# < 1 || $# > 4 )); then
    echo "Usage: bash train_all.sh GPU_ID [GPU_ID ...] (one to four distinct CUDA devices)" >&2
    exit 2
fi
ids=("$@")
seen=" "
for id in "$@"; do
    if [[ ! "$id" =~ ^[0-9]+$ || "$seen" == *" $id "* ]]; then
        echo "Expected distinct numeric GPU IDs, got $*" >&2
        exit 2
    fi
    seen+="$id "
done
for f in train.csv test.csv train_annotation train_tracking test_tracking; do
    if [[ ! -e "data/$f" ]]; then
        echo "Missing data/$f in $PWD" >&2
        exit 1
    fi
done
for f in features artifacts recurrent ensemble submissions logs; do
    if [[ -e "$f" ]]; then
        echo "$f already exists. Choose a new directory to avoid reusing previous results." >&2
        exit 1
    fi
done
for id in "$@"; do
    CUDA_VISIBLE_DEVICES="$id" python -c 'import torch; print("Training device:", torch.cuda.get_device_name(0))'
done
mkdir logs artifacts recurrent ensemble submissions
echo "Preparing features. See logs/prep.log for progress."
python "$src/prepare.py" >logs/prep.log 2>&1

for arch in artifacts recurrent; do
    args=()
    if [[ "$arch" = recurrent ]]; then
        args=(--width 64 --steps 4000 --seed 6177 --recurrent)
    fi
    # Each model sees one GPU. If fewer than four are available, run folds in waves.
    for ((base=0; base<4; base+=$#)); do
        pids=()
        for ((i=0; i<$# && base+i<4; ++i)); do
            f=$((base+i))
            echo "Training $arch, fold $f on GPU ${ids[$i]}"
            CUDA_VISIBLE_DEVICES="${ids[$i]}" python "$src/train.py" --fold "$f" --output "$arch" "${args[@]}" \
                >"logs/${arch}_fold$f.log" 2>&1 &
            pids+=($!)
        done
        failed=0
        for pid in "${pids[@]}"; do
            wait "$pid" || failed=1
        done
        if (( failed )); then
            echo "Training failed. Inspect logs/${arch}_fold*.log" >&2
            exit 1
        fi
    done
    python "$src/evaluate.py" --source "$arch" >"logs/${arch}_eval.log" 2>&1
done
python "$src/combine.py"
python "$src/evaluate.py" --source ensemble | tee logs/ensemble_eval.log
python "$src/export.py" ensemble
python "$src/inference.py"

#!/usr/bin/env bash
# Multi-GPU runner for run_bone.py: shard manifest -> N processes -> merge.
#
# Each pair fit is fully independent, so we get near-linear speedup with no
# code changes inside Benchmark. Shards are round-robin slices of the input
# manifest so every shard sees a balanced cross-section of animals.
#
# Usage:
#   bash scripts/run_bone_multi.sh           # N=4 GPUs (default)
#   bash scripts/run_bone_multi.sh 8         # N=8
#
# Env overrides (all optional):
#   MANIFEST_PATH    base manifest        (default: data/pair_manifests/n25_k40_seed0.json)
#   TRIAL_NAME       merged trial name    (default: gb_dt4d_no_r__n25_k40)
#   LIMIT            cap fits per shard   (default: unset — run everything)
#
# Outputs:
#   results/<TRIAL_NAME>__shard<i>/gb/pair_metrics.json   (per-shard)
#   results/<TRIAL_NAME>/gb/pair_metrics.json             (merged final)
#   logs/<TRIAL_NAME>/shard_<i>.log                       (one log per shard)

set -euo pipefail

N=${1:-4}
MANIFEST_PATH=${MANIFEST_PATH:-data/pair_manifests/n25_k40_seed0.json}
TRIAL_NAME=${TRIAL_NAME:-gb_dt4d_no_r__n25_k40}
LIMIT=${LIMIT:-}

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

SHARD_DIR=tmp/shards/${TRIAL_NAME}
LOG_DIR=logs/${TRIAL_NAME}
FINAL_OUT=results/${TRIAL_NAME}/gb/pair_metrics.json

mkdir -p "$SHARD_DIR" "$LOG_DIR"

echo "==> 1/3 splitting $MANIFEST_PATH into $N shards"
python scripts/split_manifest.py \
    --manifest "$MANIFEST_PATH" \
    --n_shards "$N" \
    --out_dir  "$SHARD_DIR"

echo
echo "==> 2/3 launching $N workers (one per GPU)"
PIDS=()
for ((i=0; i<N; i++)); do
    SHARD_TRIAL="${TRIAL_NAME}__shard${i}"
    SHARD_MANIFEST="$SHARD_DIR/shard_${i}.json"
    SHARD_LOG="$LOG_DIR/shard_${i}.log"

    env \
        MANIFEST_PATH="$SHARD_MANIFEST" \
        TRIAL_NAME="$SHARD_TRIAL" \
        LIMIT="$LIMIT" \
        CUDA_VISIBLE_DEVICES="$i" \
        nohup python run_bone.py > "$SHARD_LOG" 2>&1 &

    PIDS+=($!)
    echo "  shard $i -> GPU $i, PID ${PIDS[$i]}, log $SHARD_LOG"
done

echo
echo "==> waiting for all $N shards to finish (tail any log to monitor)"
FAIL=0
for pid in "${PIDS[@]}"; do
    if ! wait "$pid"; then
        FAIL=1
    fi
done
if [[ $FAIL -ne 0 ]]; then
    echo "ERROR: at least one shard failed; check $LOG_DIR/*.log" >&2
    exit 1
fi

echo
echo "==> 3/3 merging shard results -> $FINAL_OUT"
SHARD_JSONS=()
for ((i=0; i<N; i++)); do
    SHARD_JSONS+=("results/${TRIAL_NAME}__shard${i}/gb/pair_metrics.json")
done
python scripts/merge_pair_metrics.py \
    "${SHARD_JSONS[@]}" \
    --output "$FINAL_OUT" \
    --source_manifest "$MANIFEST_PATH"

echo
echo "==> done. final metrics: $FINAL_OUT"

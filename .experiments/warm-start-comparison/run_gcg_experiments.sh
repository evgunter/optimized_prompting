#!/bin/bash
set -e

cd /Users/ev/.mng/worktrees/update-e53b84366cd24500b4d4422a4ab8c705

WARM_PROMPT=" John fox Over In John Matt simple Ch brown scJust chicken How dog brown jumped lazy bringing 15The"
TARGET=/tmp/target.txt
STEPS=100
TOPK=256
BATCH=512

echo "=== Starting GCG experiments ($(date)) ==="
echo "Steps per run: $STEPS"

# Warm start runs
for i in $(seq 0 9); do
    echo ""
    echo "=== Warm start run $i ($(date)) ==="
    rm -f .experiments/warm-start-comparison/gcg_warm/run_${i}/history.jsonl
    uv run optimized_prompting/optimize_gcg.py "$TARGET" \
        --initial-prompt "$WARM_PROMPT" \
        --num-steps "$STEPS" --topk "$TOPK" --batch-size "$BATCH" \
        --output-dir .experiments/warm-start-comparison/gcg_warm/run_${i} 2>&1
done

# Random start runs
for i in $(seq 0 9); do
    echo ""
    echo "=== Random start run $i ($(date)) ==="
    rm -f .experiments/warm-start-comparison/gcg_random/run_${i}/history.jsonl
    uv run optimized_prompting/optimize_gcg.py "$TARGET" \
        --random 20 \
        --num-steps "$STEPS" --topk "$TOPK" --batch-size "$BATCH" \
        --output-dir .experiments/warm-start-comparison/gcg_random/run_${i} 2>&1
done

echo ""
echo "=== All GCG experiments complete ($(date)) ==="

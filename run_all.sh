#!/usr/bin/env bash
# run_all.sh - end-to-end reproduction of the paper pipeline
#
# Order:
#   1. Full ablation matrix (50 runs; use --quick to smoke test)
#   2. Aggregate LaTeX tables
#   3. Sensor-dropout fault tolerance (FD002, FD004)
#   4. MC-Dropout uncertainty (FD002, FD004)
#   5. Expert-regime + V_hat interpretability
#   6. Publication figures
#
# Usage:
#   bash run_all.sh
#   bash run_all.sh --quick
set -e
QUICK=""
if [ "$1" = "--quick" ]; then QUICK="--quick"; fi

echo "=== 1/6  Ablation matrix =========================================="
python3 experiments/run_ablations.py $QUICK

echo "=== 2/6  Aggregate results ========================================"
python3 experiments/aggregate_results.py

for DS in FD002 FD004; do
    CKPT="./checkpoints/${DS}_full_s42/best_model.pt"
    if [ ! -f "$CKPT" ]; then
        echo "[warn] $CKPT missing; skipping downstream for $DS"
        continue
    fi

    echo "=== 3/6  Sensor dropout ($DS) ================================="
    python3 experiments/sensor_dropout.py --ckpt "$CKPT" --dataset $DS \
        --out "./results/sensor_dropout_${DS}.json"

    echo "=== 4/6  Uncertainty ($DS) ===================================="
    python3 experiments/uncertainty.py --ckpt "$CKPT" --dataset $DS \
        --out "./results/uncertainty_${DS}.json"

    echo "=== 5/6  Expert analysis ($DS) ================================"
    python3 experiments/expert_analysis.py --ckpt "$CKPT" --dataset $DS \
        --out "./results/expert_analysis_${DS}.json"
done

echo "=== 6/6  Paper figures ============================================"
python3 experiments/paper_figures.py

echo ""
echo "Done. Tables in ./results/tables/ | Figures in ./results/figures/"

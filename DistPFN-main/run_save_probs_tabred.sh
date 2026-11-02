#!/bin/bash
#SBATCH --job-name=tabred_stage1
#SBATCH --output=logs/tabred_stage1_%j.out
#SBATCH --error=logs/tabred_stage1_%j.err
#SBATCH --time=24:00:00
#SBATCH --mem=64G
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8

set -e
mkdir -p logs

echo "=== TabReD Stage 1: Save Probs ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node:   $SLURM_NODELIST"
echo "Start:  $(date)"

cd /path/to/DistPFN-main   # <-- UPDATE THIS to your cluster path

# Install tabred if needed
pip install tabred --break-system-packages --quiet 2>/dev/null || true

# Run all 3 datasets (or pass specific ones as args)
python src/evals/eval_save_probs_tabred.py homesite-insurance ecom-offers homecredit-default

echo "Done: $(date)"

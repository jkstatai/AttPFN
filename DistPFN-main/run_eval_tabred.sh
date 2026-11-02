#!/bin/bash
#SBATCH --job-name=tabred_stage2
#SBATCH --output=logs/tabred_stage2_%j.out
#SBATCH --error=logs/tabred_stage2_%j.err
#SBATCH --time=02:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4

set -e
mkdir -p logs

echo "=== TabReD Stage 2: Apply Corrections ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Start:  $(date)"

cd /path/to/DistPFN-main   # <-- UPDATE THIS to your cluster path

for METHOD in tabpfn distpfn_t inverse_prior; do
    echo ""
    echo "--- Method: $METHOD ---"
    python src/evals/eval_tabred.py $METHOD
done

echo ""
echo "Done: $(date)"

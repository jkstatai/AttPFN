#!/bin/bash
#SBATCH --job-name=tabred_stage1
#SBATCH --mail-user=jk201@rice.edu
#SBATCH --mail-type=ALL
#SBATCH --account=ml75
#SBATCH --partition=commons
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:h200:1
#SBATCH --time=24:00:00
#SBATCH --output=logs/tabred_stage1_%j.out
#SBATCH --error=logs/tabred_stage1_%j.err

module load GCCcore/13.2.0 Python/3.11.5
module load CUDA/12.4.0
module load git

export TABPFN_TOKEN="tabpfn_sk_PJUW_BtQaD_Z39_OAF_B_67cYbxG"

echo "Job ID: $SLURM_JOB_ID"
echo "Node:   $SLURM_NODELIST"

cd /scratch/jk201/AttPFN/DistPFN-main
pip install tabred --break-system-packages --quiet 2>/dev/null || true
python src/evals/eval_save_probs_tabred.py homesite-insurance ecom-offers homecredit-default
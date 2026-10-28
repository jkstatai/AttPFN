#!/bin/bash
#SBATCH --job-name=save_naicl_est
#SBATCH --mail-user=jk201@rice.edu
#SBATCH --mail-type=ALL
#SBATCH --account=ml75
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=2:00:00
#SBATCH --array=0-29

module load GCCcore/13.2.0 Python/3.11.5
module load git

echo "SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID"

cd /scratch/jk201/AttPFN/DistPFN-main
python -m src.evals.eval_save_probs_naicl_est

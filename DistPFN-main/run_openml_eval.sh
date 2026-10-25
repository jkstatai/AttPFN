#!/bin/bash
#SBATCH --job-name=openml_eval
#SBATCH --mail-user=jk201@rice.edu
#SBATCH --mail-type=ALL
#SBATCH --account=ml75
#SBATCH --partition=commons
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=4:00:00
#SBATCH --array=0-89

export MC_K=${MC_K:-8}
export METHOD=${METHOD:-inverse_prior}

echo "SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID  METHOD=$METHOD  MC_K=$MC_K"

module load GCCcore/13.2.0 Python/3.11.5

cd /scratch/jk201/AttPFN/DistPFN-main
python -m src.evals.eval_openml
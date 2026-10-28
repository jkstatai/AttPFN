#!/bin/bash
#SBATCH --job-name=eval_naicl_est
#SBATCH --mail-user=jk201@rice.edu
#SBATCH --mail-type=ALL
#SBATCH --account=ml75
#SBATCH --partition=commons
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=0:30:00
#SBATCH --array=0-89

module load GCCcore/13.2.0 Python/3.11.5
module load git

echo "SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID"

cd /scratch/jk201/AttPFN/DistPFN-main
METHOD=${METHOD:-tabpfn} python -m src.evals.eval_openml_naicl_est

#!/bin/bash
#SBATCH --job-name=tabred_stage2
#SBATCH --mail-user=jk201@rice.edu
#SBATCH --mail-type=ALL
#SBATCH --account=ml75
#SBATCH --partition=commons
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/tabred_stage2_%j.out
#SBATCH --error=logs/tabred_stage2_%j.err

module load GCCcore/13.2.0 Python/3.11.5
module load git

cd /scratch/jk201/AttPFN/DistPFN-main

for METHOD in tabpfn distpfn_t inverse_prior; do
    echo "--- Method: $METHOD ---"
    python src/evals/eval_tabred.py $METHOD
done
#!/bin/bash
#SBATCH --job-name=structured_s2_cpu
#SBATCH --mail-user=jk201@rice.edu
#SBATCH --mail-type=ALL
#SBATCH --account=ml75
#SBATCH --partition=commons
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00

module load GCCcore/13.2.0 Python/3.11.5
module load git

cd /scratch/jk201/AttPFN/DistPFN-main

for DATASET in diabetes_readmission college_scorecard; do
    for METHOD in tabpfn distpfn_t response_transport; do
        echo "===== DATASET=$DATASET METHOD=$METHOD ====="
        DATASET=$DATASET METHOD=$METHOD python -m src.evals.eval_tableshift_structured
    done
done

#!/bin/bash
#SBATCH --job-name=eval_tableshift_diabetes_testcorr
#SBATCH --mail-user=jk201@rice.edu
#SBATCH --mail-type=ALL
#SBATCH --account=ml75
#SBATCH --partition=commons
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00

module load GCCcore/13.2.0 Python/3.11.5
module load git

cd /scratch/jk201/AttPFN/DistPFN-main

for METHOD in tabpfn distpfn_t inverse_prior platt_scaling distpfn_residual_platt distpfn_residual_beta distpfn_residual_rbf response_transport; do
    echo "Running METHOD=$METHOD"
    METHOD=$METHOD python -m src.evals.eval_tableshift_diabetes_testcorr
done
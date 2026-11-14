#!/bin/bash
#SBATCH --job-name=joint_s2_cpu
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

echo "Running Stage 2: joint shift eval"

cd /scratch/jk201/AttPFN/DistPFN-main
git pull

python -m src.evals.eval_tableshift_joint_shift \
    --cache-dir /scratch/jk201/AttPFN/DistPFN-main/data/joint_shift_benchmark \
    --results-dir /scratch/jk201/AttPFN/DistPFN-main/results/joint_shift_benchmark

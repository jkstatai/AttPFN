#!/bin/bash
#SBATCH --job-name=align_s2_agg
#SBATCH --mail-user=jk201@rice.edu
#SBATCH --mail-type=ALL
#SBATCH --account=ml75
#SBATCH --partition=commons
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00

module load GCCcore/13.2.0 Python/3.11.5
module load git

echo "Running Stage 2 aggregate (all datasets)"

cd /scratch/jk201/AttPFN/DistPFN-main
git pull

# No --ids filter: scan all cases already written, skip re-evaluation (cases/caseid/done.json exists),
# then aggregate everything and write summary.csv
PYTHONPATH=/scratch/jk201/AttPFN/DistPFN-main \
python /scratch/jk201/AttPFN/ICML/eval/eval_alignment.py \
    --cache-dir /scratch/jk201/AttPFN/ICML/data/joint_alignment_benchmark \
    --results-dir /scratch/jk201/AttPFN/ICML/results/joint_alignment_benchmark \
    --no-platt

#!/bin/bash
#SBATCH --job-name=distpfn
#SBATCH --mail-user=jk201@rice.edu
#SBATCH --mail-type=ALL
#SBATCH --account=ml75
#SBATCH --partition=commons
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8000m
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:1

cd /scratch/jk201/AttPFN/DistPFN-main

module load GCCcore/13.2.0 Python/3.11.5
pip install --user tabpfn openml scikit-learn tqdm torch pandas

python -m src.evals.eval_TABPFN_shift_O

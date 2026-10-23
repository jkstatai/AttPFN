#!/bin/bash
#SBATCH --job-name=eval
#SBATCH --array=0-89
#SBATCH --time=0:30:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=2
#SBATCH --output=logs/eval_%x_%A_%a.out

source ~/.bashrc
conda activate your_env

cd /scratch/jk201/AttPFN/DistPFN-main

python -m src.evals.eval_openml

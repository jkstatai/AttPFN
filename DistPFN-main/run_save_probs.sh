#!/bin/bash
#SBATCH --job-name=save_probs
#SBATCH --array=0-89
#SBATCH --time=4:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/save_probs_%A_%a.out

source ~/.bashrc
conda activate your_env

cd /scratch/jk201/AttPFN/DistPFN-main

python -m src.evals.eval_save_probs

#!/bin/bash
#SBATCH --job-name=save_tableshift_2set_testcorr
#SBATCH --mail-user=jk201@rice.edu
#SBATCH --mail-type=ALL
#SBATCH --account=ml75
#SBATCH --partition=commons
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:h200:1
#SBATCH --time=24:00:00

module load GCCcore/13.2.0 Python/3.11.5
module load CUDA/12.4.0
module load git

export TABPFN_TOKEN="tabpfn_sk_PJUW_BtQaD_Z39_OAF_B_67cYbxG"

pip install xport --break-system-packages --quiet
pip install tableshift --break-system-packages --quiet

cd /scratch/jk201/AttPFN/DistPFN-main

for DATASET in nhanes_lead college_scorecard; do
    echo "===== DATASET=$DATASET ====="
    DATASET=$DATASET python -m src.evals.eval_save_probs_tableshift_2set_testcorr
done

#!/bin/bash
#SBATCH --job-name=align_s1_gpu
#SBATCH --mail-user=jk201@rice.edu
#SBATCH --mail-type=ALL
#SBATCH --account=ml75
#SBATCH --partition=commons
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:h100:1
#SBATCH --time=24:00:00
#SBATCH --array=0-1264

module load GCCcore/13.2.0 Python/3.11.5
module load CUDA/12.4.0
module load git

export TABPFN_TOKEN="tabpfn_sk_PJUW_BtQaD_Z39_OAF_B_67cYbxG"

echo "SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID"

cd /scratch/jk201/AttPFN/DistPFN-main
git pull

PYTHONPATH=/scratch/jk201/AttPFN/DistPFN-main \
python /scratch/jk201/AttPFN/ICML/eval/eval_save_probs_alignment.py \
    --model-version v3.5 \
    --device cuda \
    --n-estimators 8 \
    --families all \
    --cache-dir /scratch/jk201/AttPFN/ICML/data/joint_alignment_benchmark \
    --reuse-cache-dir /scratch/jk201/AttPFN/ICML/data/joint_shift_benchmark \
    --reuse-protocol 3cd008212ee9

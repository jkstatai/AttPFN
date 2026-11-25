#!/bin/bash
#SBATCH --job-name=joint_ot_s1_gpu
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
#SBATCH --array=0-279

# Stage 1 for the NEW method. 280 tasks = the 56 datasets that completed in the
# original joint_shift_benchmark cache x 5 seeds (--ids-from-reuse). The 12 alpha
# profiles are REUSED from that cache after hash + probe checks; only the 5 OT views
# and the slope views are new TabPFN predictions. Indices past the task list exit 0.
# Check the task count first with:  ... eval_save_probs_tableshift_joint_shift_ot.py <same args> --list-tasks

module load GCCcore/13.2.0 Python/3.11.5
module load CUDA/12.4.0
module load git

export TABPFN_TOKEN="tabpfn_sk_PJUW_BtQaD_Z39_OAF_B_67cYbxG"

echo "SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID"

cd /scratch/jk201/AttPFN/DistPFN-main
git pull

PYTHONPATH=/scratch/jk201/AttPFN/DistPFN-main \
python /scratch/jk201/AttPFN/ICML/eval/eval_save_probs_tableshift_joint_shift_ot.py \
    --model-version v3.5 \
    --device cuda \
    --n-estimators 8 \
    --families all \
    --cache-dir /scratch/jk201/AttPFN/ICML/data/joint_shift_ot \
    --reuse-cache-dir /scratch/jk201/AttPFN/ICML/data/joint_shift_benchmark \
    --reuse-protocol 3cd008212ee9 \
    --ids-from-reuse

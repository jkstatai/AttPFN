#!/bin/bash
#SBATCH --job-name=align_s2_cpu
#SBATCH --mail-user=jk201@rice.edu
#SBATCH --mail-type=ALL
#SBATCH --account=ml75
#SBATCH --partition=commons
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --array=0-252

module load GCCcore/13.2.0 Python/3.11.5
module load git

echo "SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID"

cd /scratch/jk201/AttPFN/DistPFN-main
git pull

CACHE_DIR=/scratch/jk201/AttPFN/ICML/data/joint_alignment_benchmark

# Get the protocol directory (first one found)
PROTO_DIR=$(ls -d $CACHE_DIR/protocol_* 2>/dev/null | head -1)
if [ -z "$PROTO_DIR" ]; then
    echo "ERROR: No protocol directory found in $CACHE_DIR"
    exit 1
fi

# Get sorted list of dataset directories, pick by array index
DATASET_DIR=$(ls -d $PROTO_DIR/dataset_* 2>/dev/null | sort | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
if [ -z "$DATASET_DIR" ]; then
    echo "ERROR: No dataset directory for index $SLURM_ARRAY_TASK_ID"
    exit 1
fi

DATASET_ID=$(basename $DATASET_DIR | sed 's/dataset_//')
echo "Running dataset_id=$DATASET_ID"

# All tasks share the same results dir; cases/caseid/ dirs use hash keys so no collision
PYTHONPATH=/scratch/jk201/AttPFN/DistPFN-main \
python /scratch/jk201/AttPFN/ICML/eval/eval_alignment.py \
    --cache-dir $CACHE_DIR \
    --results-dir /scratch/jk201/AttPFN/ICML/results/joint_alignment_benchmark \
    --ids "$DATASET_ID" \
    --no-platt

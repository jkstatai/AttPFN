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
#SBATCH --time=04:00:00
#SBATCH --array=0-55

module load GCCcore/13.2.0 Python/3.11.5
module load git

echo "SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID"

cd /scratch/jk201/AttPFN/DistPFN-main
git pull

CACHE_DIR=/scratch/jk201/AttPFN/ICML/data/joint_alignment_benchmark
ID_FILE=/scratch/jk201/AttPFN/ICML/data/alignment_dataset_ids.txt

# Build dataset id list if not exists (only datasets that have pkl files)
if [ ! -f "$ID_FILE" ]; then
    PROTO_DIR=$(ls -d $CACHE_DIR/protocol_* 2>/dev/null | head -1)
    python3 -c "
from pathlib import Path
proto = Path('$PROTO_DIR')
ids = set()
for p in proto.glob('dataset_*/seed_*/*.pkl'):
    ids.add(p.parts[-3].replace('dataset_',''))
for i in sorted(ids, key=lambda x: int(x)):
    print(i)
" > $ID_FILE
    echo "Built dataset id list: $(wc -l < $ID_FILE) datasets"
fi

DATASET_ID=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $ID_FILE)
if [ -z "$DATASET_ID" ]; then
    echo "No dataset for index $SLURM_ARRAY_TASK_ID, exiting cleanly"
    exit 0
fi

echo "Running dataset_id=$DATASET_ID"

PYTHONPATH=/scratch/jk201/AttPFN/DistPFN-main \
python /scratch/jk201/AttPFN/ICML/eval/eval_alignment.py \
    --cache-dir $CACHE_DIR \
    --results-dir /scratch/jk201/AttPFN/ICML/results/joint_alignment_benchmark \
    --ids "$DATASET_ID" \
    --no-platt

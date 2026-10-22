#!/bin/bash
#SBATCH --job-name=openml_eval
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
#SBATCH --array=0-269

# ── Load modules ──────────────────────────────────────────────────────────────
module load GCCcore/13.2.0 Python/3.11.5
module load CUDA/12.4.0
module load git

# ── Ensure required packages are installed ────────────────────────────────────
echo "Checking/installing required packages..."
pip install --quiet --break-system-packages \
    tabpfn \
    scikit-learn \
    numpy \
    pandas \
    tqdm \
    torch \
    openml

echo "Package check done."

# ── Determine METHOD from SLURM array block ───────────────────────────────────
# Array 0-269:
#   Block 0 (0-89):   tabpfn
#   Block 1 (90-179): distpfn_t
#   Block 2 (180-269): attpfn
BLOCK=$((SLURM_ARRAY_TASK_ID / 90))
if [ $BLOCK -eq 0 ]; then
    export METHOD=tabpfn
elif [ $BLOCK -eq 1 ]; then
    export METHOD=distpfn_t
else
    export METHOD=attpfn
fi

# ── Remap task ID to 0-89 within each block ───────────────────────────────────
export SLURM_ARRAY_TASK_ID=$((SLURM_ARRAY_TASK_ID % 90))

echo "SLURM BLOCK=${BLOCK}, METHOD=${METHOD}, remapped TASK_ID=${SLURM_ARRAY_TASK_ID}"

# ── TabPFN auth token ─────────────────────────────────────────────────────────
export TABPFN_TOKEN="tabpfn_sk_PJUW_BtQaD_Z39_OAF_B_67cYbxG"

# ── Run evaluation ────────────────────────────────────────────────────────────
cd /scratch/jk201/AttPFN/DistPFN-main
python -m src.evals.eval_ATTPFN_openml

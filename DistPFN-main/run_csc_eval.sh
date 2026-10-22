#!/bin/bash
#SBATCH --job-name=csc_eval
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
#SBATCH --array=0-89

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

# ── CSC only: one block of 90 tasks (6 betas x 3 alphas x 5 seeds) ───────────
export METHOD=csc

echo "METHOD=${METHOD}, TASK_ID=${SLURM_ARRAY_TASK_ID}"

# ── TabPFN auth token ─────────────────────────────────────────────────────────
export TABPFN_TOKEN="tabpfn_sk_PJUW_BtQaD_Z39_OAF_B_67cYbxG"

# ── Run evaluation ────────────────────────────────────────────────────────────
cd /scratch/jk201/AttPFN/DistPFN-main
python -m src.evals.eval_CSC_openml

#!/bin/bash
#SBATCH --job-name=distpfn_test
#SBATCH --mail-user=jk201@rice.edu
#SBATCH --mail-type=ALL
#SBATCH --account=ml75
#SBATCH --partition=commons
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4000m
#SBATCH --gres=gpu:h200:1
#SBATCH --time=00:30:00

module load GCCcore/13.2.0 Python/3.11.5
module load CUDA/12.4.0

pip install --user tabpfn openml scikit-learn tqdm torch pandas

export TABPFN_TOKEN="tabpfn_sk_PJUW_BtQaD_Z39_OAF_B_67cYbxGZwOSprBnMF2EAUo"

cd /scratch/jk201/AttPFN/DistPFN-main
python -m src.evals.eval_TABPFN_shift_O

#!/bin/bash
#SBATCH --job-name=attpfn_ts
#SBATCH --mail-user=jk201@rice.edu
#SBATCH --mail-type=ALL
#SBATCH --account=ml75
#SBATCH --partition=commons
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8000m
#SBATCH --gres=gpu:h200:1
#SBATCH --time=24:00:00
#SBATCH --array=0-4

module load GCCcore/13.2.0 Python/3.11.5
module load CUDA/12.4.0
module load git

pip install -q --user tabpfn scikit-learn tqdm torch pandas
pip install -q --user --no-deps git+https://github.com/mlfoundations/tableshift
pip install -q --user ray datasets category_encoders fairlearn frozendict folktables h5py openpyxl "xport==2.0.2"
sed -i 's/^import xport.v56//' /home/jk201/.local/lib/python3.11/site-packages/tableshift/core/utils.py 2>/dev/null || true

export TABPFN_TOKEN="tabpfn_sk_PJUW_BtQaD_Z39_OAF_B_67cYbxG"

cd /scratch/jk201/AttPFN/DistPFN-main
python -m src.evals.eval_ATTPFN_tableshift
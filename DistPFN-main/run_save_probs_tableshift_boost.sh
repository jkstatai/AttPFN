#!/bin/bash
#SBATCH --job-name=boost_s1_cpu
#SBATCH --mail-user=jk201@rice.edu
#SBATCH --mail-type=ALL
#SBATCH --account=ml75
#SBATCH --partition=commons
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00

# CPU only - no GPU needed
module load GCCcore/13.2.0 Python/3.11.5
module load git

pip install tableshift --break-system-packages --quiet

# Patch tableshift
python3 << 'PATCH'
path = "/home/jk201/.local/lib/python3.11/site-packages/tableshift/core/utils.py"
with open(path, 'r') as f:
    content = f.read()
content = content.replace("import xport.v56\n", "")
content = content.replace("import xport\n", "")
content = content.replace(
    "        obj = xport.v56.load(f)",
    "        import pandas as _pd_xpt\n        return _pd_xpt.read_sas(f.name, format='xport', encoding='utf-8', chunksize=None)"
)
with open(path, 'w') as f:
    f.write(content)

path = "/home/jk201/.local/lib/python3.11/site-packages/tableshift/core/discretization.py"
with open(path, 'r') as f:
    content = f.read()
if "import numpy as np\n        try:\n            X = self._validate_data" not in content:
    content = content.replace(
        "        X = self._validate_data(X, dtype=\"numeric\", force_all_finite=False)",
        "        import numpy as np\n        try:\n            X = self._validate_data(X, dtype=\"numeric\", force_all_finite=False)\n        except AttributeError:\n            X = X.to_numpy() if hasattr(X, \"to_numpy\") else np.array(X, dtype=float)"
    )
if "import numpy as np\n        dtype = (np.float64" not in content:
    content = content.replace(
        "        dtype = (np.float64, np.float32) if self.dtype is None else self.dtype",
        "        import numpy as np\n        dtype = (np.float64, np.float32) if self.dtype is None else self.dtype"
    )
old_trans = "            Xt = self._validate_data(X, copy=True, dtype=dtype, reset=False,\n                                 force_all_finite=False)"
new_trans = "            try:\n                Xt = self._validate_data(X, copy=True, dtype=dtype, reset=False,\n                                     force_all_finite=False)\n            except AttributeError:\n                Xt = np.array(X, dtype=dtype[0] if isinstance(dtype, tuple) else dtype, copy=True)"
if old_trans in content and new_trans not in content:
    content = content.replace(old_trans, new_trans)
with open(path, 'w') as f:
    f.write(content)
print("Patches done.")
PATCH

cd /scratch/jk201/AttPFN/DistPFN-main
git pull

# college_scorecard boost pkl already exists; only run diabetes
for DATASET in diabetes_readmission; do
    echo "===== DATASET=$DATASET Stage 1b (CPU, format conversion) ====="
    DATASET=$DATASET OVERWRITE=1 python -m src.evals.eval_save_probs_tableshift_boost
done
#!/bin/bash
#SBATCH --job-name=save_ts_h200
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

pip install tableshift --break-system-packages --quiet

# Patch tableshift for Python 3.11 + newer sklearn/pandas compatibility
python3 << 'PATCH'
# --- Fix 1: utils.py (xport.v56 -> pandas.read_sas) ---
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
print("Patched utils.py")

# --- Fix 2: discretization.py (_validate_data removed in newer sklearn) ---
path = "/home/jk201/.local/lib/python3.11/site-packages/tableshift/core/discretization.py"
with open(path, 'r') as f:
    content = f.read()
# Fix fit method: add numpy import, simplify try/except
old_fit = "        try:\n            X = self._validate_data(X, dtype=\"numeric\", force_all_finite=False)\n        except AttributeError:\n            X = X.to_numpy() if hasattr(X, \"to_numpy\") else X"
new_fit = "        import numpy as np\n        try:\n            X = self._validate_data(X, dtype=\"numeric\", force_all_finite=False)\n        except AttributeError:\n            X = X.to_numpy() if hasattr(X, \"to_numpy\") else np.array(X, dtype=float)"
if old_fit in content and new_fit not in content:
    content = content.replace(old_fit, new_fit)
    print("Patched discretization.py fit")
elif new_fit in content:
    print("discretization.py fit already patched")
else:
    # fresh install version
    orig_fit = '            X = self._validate_data(X, dtype="numeric", force_all_finite=False)'
    fresh_new = '        import numpy as np\n        try:\n            X = self._validate_data(X, dtype="numeric", force_all_finite=False)\n        except AttributeError:\n            X = X.to_numpy() if hasattr(X, "to_numpy") else np.array(X, dtype=float)'
    if orig_fit in content:
        # find and replace the whole block
        import re
        content = re.sub(
            r'        X = self\._validate_data\(X, dtype="numeric", force_all_finite=False\)',
            fresh_new, content, count=1)
        print("Patched discretization.py fit (fresh)")
# Fix transform method: ensure numpy imported before use
if "import numpy as np\n        dtype = (np.float64" not in content:
    content = content.replace(
        "        dtype = (np.float64, np.float32) if self.dtype is None else self.dtype",
        "        import numpy as np\n        dtype = (np.float64, np.float32) if self.dtype is None else self.dtype"
    )
    print("Patched discretization.py transform numpy import")
# Fix _validate_data in transform
old_trans = "            Xt = self._validate_data(X, copy=True, dtype=dtype, reset=False,\n                                 force_all_finite=False)"
new_trans = "            try:\n                Xt = self._validate_data(X, copy=True, dtype=dtype, reset=False,\n                                     force_all_finite=False)\n            except AttributeError:\n                Xt = np.array(X, dtype=dtype[0] if isinstance(dtype, tuple) else dtype, copy=True)"
if old_trans in content and new_trans not in content:
    content = content.replace(old_trans, new_trans)
    print("Patched discretization.py transform _validate_data")
with open(path, 'w') as f:
    f.write(content)
print("All patches done.")
PATCH

cd /scratch/jk201/AttPFN/DistPFN-main

for DATASET in college_scorecard; do
    echo "===== DATASET=$DATASET ====="
    DATASET=$DATASET python -m src.evals.eval_save_probs_tableshift_2set_testcorr
done
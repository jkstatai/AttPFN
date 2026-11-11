#!/bin/bash
#SBATCH --job-name=save_tableshift_2set_testcorr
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

# Patch tableshift: fix xport.v56, DIVISION, and discretization bugs
python3 << 'PATCH'
# --- Fix 1: utils.py (xport.v56 -> pandas.read_sas) ---
path = "/home/jk201/.local/lib/python3.11/site-packages/tableshift/core/utils.py"
with open(path, 'r') as f:
    content = f.read()
content = content.replace("import xport.v56\n", "")
content = content.replace("import xport\n", "")
old = "        obj = xport.v56.load(f)"
new = "        import pandas as _pd_xpt\n        return _pd_xpt.read_sas(f.name, format='xport', encoding='utf-8', chunksize=None)"
content = content.replace(old, new)
with open(path, 'w') as f:
    f.write(content)
print("Patched utils.py")

# --- Fix 2: features.py (DIVISION column) ---
path = "/home/jk201/.local/lib/python3.11/site-packages/tableshift/core/features.py"
with open(path, 'r') as f:
    content = f.read()
marker = "transformed = self.transform_features(data)"
patch_a = "\n        if domain_label_colname and domain_label_colname not in transformed.columns:\n            transformed[domain_label_colname] = data[domain_label_colname].values\n            try:\n                transformed[domain_label_colname] = transformed[domain_label_colname].astype(data[domain_label_colname].dtype)\n            except Exception:\n                transformed[domain_label_colname] = transformed[domain_label_colname].astype(str)"
if marker in content and patch_a not in content:
    content = content.replace(marker, marker + patch_a)
marker2 = "transformed = self.fit_transform_domain_labels(transformed, domain_label_colname)"
patch_b = "        transformed[domain_label_colname] = transformed[domain_label_colname].astype(object)\n        "
if marker2 in content and patch_b not in content:
    content = content.replace(marker2, patch_b + marker2)
with open(path, 'w') as f:
    f.write(content)
print("Patched features.py")

# --- Fix 3: discretization.py (_validate_data removed in newer sklearn) ---
path = "/home/jk201/.local/lib/python3.11/site-packages/tableshift/core/discretization.py"
with open(path, 'r') as f:
    content = f.read()
old = 'X = self._validate_data(X, dtype="numeric", force_all_finite=False)'
new = 'try:\n            X = self._validate_data(X, dtype="numeric", force_all_finite=False)\n        except AttributeError:\n            import numpy as np\n            X = np.array(X, dtype=float)'
if old in content and new not in content:
    content = content.replace(old, new)
    with open(path, 'w') as f:
        f.write(content)
print("Patched discretization.py")
PATCH

cd /scratch/jk201/AttPFN/DistPFN-main

for DATASET in college_scorecard; do
    echo "===== DATASET=$DATASET ====="
    DATASET=$DATASET python -m src.evals.eval_save_probs_tableshift_2set_testcorr
done
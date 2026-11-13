"""
Stage 1b (CPU): Prepare RT feature cache for RT Feature Boost.

Reads the existing mean-shift pkl and loads X_val/X_test from TableShift.
NO TabPFN calls, NO GPU required.

Usage:
    DATASET=diabetes_readmission python -m src.evals.eval_save_probs_tableshift_boost
    DATASET=college_scorecard    python -m src.evals.eval_save_probs_tableshift_boost

Reads:  probs_tableshift_{DATASET}_2set_testcorr_val.pkl
Saves:  probs_tableshift_{DATASET}_boost_val.pkl
"""
import os, pickle, warnings
import numpy as np
from pathlib import Path

warnings.filterwarnings("ignore")

DATASET   = os.environ.get("DATASET", "diabetes_readmission")
ROOT      = Path("/scratch/jk201/AttPFN/DistPFN-main")
# Try 2set_testcorr first, fall back to testcorr
_in1 = ROOT / f"probs_tableshift_{DATASET}_2set_testcorr_val.pkl"
_in2 = ROOT / f"probs_tableshift_{DATASET}_testcorr_val.pkl"
IN_PATH = _in1 if _in1.exists() else _in2
print(f"Using input: {IN_PATH}")
OUT_PATH  = ROOT / f"probs_tableshift_{DATASET}_boost_val.pkl"
CACHE_DIR = "/scratch/jk201/tableshift_cache"
SCHEMA    = "rt_feature_cache_v1"

if OUT_PATH.exists() and os.environ.get("OVERWRITE", "0") != "1":
    raise FileExistsError(f"{OUT_PATH} exists. Set OVERWRITE=1 to replace.")

print(f"Loading {IN_PATH}...")
with IN_PATH.open("rb") as f:
    obj = pickle.load(f)

feat_cols = list(map(str, obj["feat_cols"]))
y_val     = np.asarray(obj["y_val"]).reshape(-1).astype(np.int64)
y_test    = np.asarray(obj["y_test"]).reshape(-1).astype(np.int64)
prior     = float(obj["train_pos_rate"])
results   = obj["results"]
alpha_grid = obj["alpha_grid"]

print(f"y_val n={len(y_val)}, pos={y_val.mean():.3f}")
print(f"y_test n={len(y_test)}, pos={y_test.mean():.3f}")

# ── Load features from TableShift ─────────────────────────────────────────────
print("Loading features from TableShift (CPU only, no TabPFN)...")
from tableshift import get_dataset
dset = get_dataset(DATASET, cache_dir=CACHE_DIR)

X_val_full,  y_val_full,  _, _ = dset.get_pandas("ood_validation")
X_test_full, y_test_full, _, _ = dset.get_pandas("ood_test")
X_train,     y_train,     _, _ = dset.get_pandas("train")

X_val_np   = X_val_full[feat_cols].fillna(0.0).values.astype(np.float32)
X_test_np  = X_test_full[feat_cols].fillna(0.0).values.astype(np.float32)
X_train_np = X_train[feat_cols].fillna(0.0).values.astype(np.float32)
y_train_np = y_train.values.astype(int)

# Check alignment
assert len(y_val)  == len(X_val_np),  f"Val alignment error: {len(y_val)} vs {len(X_val_np)}"
assert len(y_test) == len(X_test_np), f"Test alignment error: {len(y_test)} vs {len(X_test_np)}"

print(f"X_val={X_val_np.shape}, X_test={X_test_np.shape}, X_train={X_train_np.shape}")

# ── Save ───────────────────────────────────────────────────────────────────────
out = {
    "schema":         SCHEMA,
    "dataset":        DATASET,
    "results":        results,
    "alpha_grid":     alpha_grid,
    "best_alpha":     obj["best_alpha"],
    "y_val":          y_val,
    "y_test":         y_test,
    "y_iid":          obj.get("y_iid"),
    "X_val":          X_val_np,
    "X_test":         X_test_np,
    "X_train":        X_train_np,
    "y_train":        y_train_np,
    "feat_cols":      feat_cols,
    "train_pos_rate": prior,
}

OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
tmp = OUT_PATH.with_suffix(".tmp")
with tmp.open("wb") as f:
    pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
os.replace(tmp, OUT_PATH)
print(f"Saved: {OUT_PATH}")
print("Ready for eval_tableshift_boost.py")
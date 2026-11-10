"""
Stage 1 (GPU): Test-time input correction for TableShift datasets.

Usage:
    DATASET=acsincome  python -m src.evals.eval_save_probs_tableshift_testcorr
    DATASET=acspubcov  python -m src.evals.eval_save_probs_tableshift_testcorr

Saves: probs_tableshift_{DATASET}_testcorr_val.pkl
"""

import os, pickle, warnings
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss

warnings.filterwarnings("ignore")

from tabpfn import TabPFNClassifier
from tableshift import get_dataset

DATASET   = os.environ.get("DATASET", "acsincome")
CACHE_DIR = "/scratch/jk201/tableshift_cache"
SAVE_PATH = f"/scratch/jk201/AttPFN/DistPFN-main/probs_tableshift_{DATASET}_2set_testcorr_val.pkl"
ALPHA_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0]

print(f"DATASET={DATASET}")
print(f"Loading {DATASET} from TableShift...")
dset = get_dataset(DATASET, cache_dir=CACHE_DIR)

X_train, y_train, _, _ = dset.get_pandas("train")
X_val,   y_val,   _, _ = dset.get_pandas("ood_validation")
X_test,  y_test,  _, _ = dset.get_pandas("ood_test")
X_iid,   y_iid,   _, _ = dset.get_pandas("id_test")

# Drop meta columns
META_COLS = ["_split"]
feat_cols = [c for c in X_train.columns if c not in META_COLS]

X_train = X_train[feat_cols].fillna(0.0)
X_val   = X_val[feat_cols].fillna(0.0)
X_test  = X_test[feat_cols].fillna(0.0)
X_iid   = X_iid[feat_cols].fillna(0.0)

X_train_np = X_train.values.astype(np.float32)
X_val_np   = X_val.values.astype(np.float32)
X_test_np  = X_test.values.astype(np.float32)
X_iid_np   = X_iid.values.astype(np.float32)
y_train_np = y_train.values.astype(int)
y_val_np   = y_val.values.astype(int)
y_test_np  = y_test.values.astype(int)
y_iid_np   = y_iid.values.astype(int)

print(f"Train:    n={len(y_train_np)}, pos rate={y_train_np.mean():.3f}")
print(f"OOD val:  n={len(y_val_np)},  pos rate={y_val_np.mean():.3f}")
print(f"OOD test: n={len(y_test_np)}, pos rate={y_test_np.mean():.3f}")
print(f"IID test: n={len(y_iid_np)},  pos rate={y_iid_np.mean():.3f}")

# ── Compute shift direction ───────────────────────────────────────────────────
mean_train = X_train_np.mean(axis=0)
mean_val   = X_val_np.mean(axis=0)
std_train  = X_train_np.std(axis=0)

shift_dir = (mean_val - mean_train).astype(np.float32)
n_zeroed  = int((std_train < 0.01).sum())
shift_dir[std_train < 0.01] = 0.0
print(f"shift_dir: {(shift_dir != 0).sum()} active features, {n_zeroed} zeroed out")

feat_arr = np.array(feat_cols)
top5_idx = np.argsort(np.abs(shift_dir))[::-1][:5]
print("Top 5 shift features:")
for i in top5_idx:
    print(f"  {feat_arr[i]}: shift={shift_dir[i]:.4f}")

# ── Subsample train if too large for TabPFN ──────────────────────────────────
MAX_TRAIN = 50000
if len(X_train_np) > MAX_TRAIN:
    rng = np.random.RandomState(42)
    idx = rng.choice(len(X_train_np), MAX_TRAIN, replace=False)
    X_train_fit = X_train_np[idx]
    y_train_fit = y_train_np[idx]
    print(f"Subsampled train: {len(X_train_np)} -> {MAX_TRAIN}")
else:
    X_train_fit = X_train_np
    y_train_fit = y_train_np

# ── Fit TabPFN once on original X_train ──────────────────────────────────────
print("\nFitting TabPFN on X_train...")
clf = TabPFNClassifier(device="cuda")
clf.fit(X_train_fit, y_train_fit)
print("TabPFN fitted.")

# ── Grid search over alpha ────────────────────────────────────────────────────
results = {}

print(f"\n{'alpha':>6}  {'val_ROC':>8}  {'val_CE':>8}")
print("-" * 30)

best_alpha   = 0.0
best_val_roc = -1.0

for alpha in ALPHA_GRID:
    X_val_corr  = (X_val_np  - alpha * shift_dir).astype(np.float32)
    X_test_corr = (X_test_np - alpha * shift_dir).astype(np.float32)
    X_iid_corr  = (X_iid_np  - alpha * shift_dir).astype(np.float32)

    p_val  = clf.predict_proba(X_val_corr)
    p_test = clf.predict_proba(X_test_corr)
    p_iid  = clf.predict_proba(X_iid_corr)

    val_roc = roc_auc_score(y_val_np, p_val[:, 1])
    val_ce  = log_loss(y_val_np, p_val)

    print(f"{alpha:>6.2f}  {val_roc:>8.4f}  {val_ce:>8.4f}")

    results[alpha] = {
        "p_val":  p_val,
        "p_test": p_test,
        "p_iid":  p_iid,
        "val_roc": val_roc,
        "val_ce":  val_ce,
    }

    if val_roc > best_val_roc:
        best_val_roc = val_roc
        best_alpha   = alpha

print(f"\nBest alpha (by val ROC): {best_alpha}  (val_ROC={best_val_roc:.4f})")

# ── Save ─────────────────────────────────────────────────────────────────────
save_obj = {
    "dataset":    DATASET,
    "results":    results,
    "best_alpha": best_alpha,
    "y_val":      y_val_np,
    "y_test":     y_test_np,
    "y_iid":      y_iid_np,
    "shift_dir":  shift_dir,
    "alpha_grid": ALPHA_GRID,
    "feat_cols":  feat_cols,
    "train_pos_rate": float(y_train_np.mean()),
}

os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
with open(SAVE_PATH, "wb") as f:
    pickle.dump(save_obj, f)

print(f"\nSaved to {SAVE_PATH}")

"""
Stage 1 (GPU): Load TabReD datasets, grid-search NAICL alpha on OOD val,
save best probs to pkl for Stage 2.
"""

import os
import sys
import pickle
import numpy as np
from pathlib import Path
from sklearn.metrics import log_loss
from tabpfn import TabPFNClassifier

# ── Config ────────────────────────────────────────────────────────────────────
DATA_ROOT = Path("/Users/justinkao/Desktop/Projects/TabShift/DistPFN-main/Tableshift/kaggle/data")
OUT_DIR   = Path("/Users/justinkao/Desktop/Projects/TabShift/DistPFN-main/data/probs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = ["homesite-insurance", "ecom-offers", "homecredit-default"]
ALPHAS   = [0.0, 0.5, 1.0, 1.5, 2.0]
N_LIST   = [4, 8, 16, 32]
SEED     = 42

# ── Helpers ───────────────────────────────────────────────────────────────────

def load_tabred(dataset_name):
    """Load TabReD dataset from numpy files."""
    root  = DATA_ROOT / dataset_name
    split = root / "splits" / "default"

    # Numeric features (always present)
    x_num = np.load(root / "x_num.npy").astype(np.float32)
    y     = np.load(root / "y.npy").astype(np.int64)

    # Optional categorical / binary features — concat if present
    parts = [x_num]
    for fname in ["x_cat.npy", "x_bin.npy"]:
        fpath = root / fname
        if fpath.exists():
            parts.append(np.load(fpath).astype(np.float32))
    X = np.concatenate(parts, axis=1) if len(parts) > 1 else x_num

    train_idx = np.load(split / "train.npy")
    val_idx   = np.load(split / "val.npy")
    test_idx  = np.load(split / "test.npy")

    X_train, y_train = X[train_idx], y[train_idx]
    X_val,   y_val   = X[val_idx],   y[val_idx]
    X_test,  y_test  = X[test_idx],  y[test_idx]

    return X_train, y_train, X_val, y_val, X_test, y_test


def augment_with_noise(X, y, alpha, rng):
    """Append noisy copy of X to train (NAICL augmentation)."""
    if alpha == 0.0:
        return X, y
    noise = rng.randn(*X.shape).astype(np.float32) * alpha
    X_noisy = X + noise
    X_aug   = np.concatenate([X, X_noisy], axis=0)
    y_aug   = np.concatenate([y, y],       axis=0)
    return X_aug, y_aug


def fit_predict(X_train, y_train, X_test, n_estimators, seed):
    """Fit TabPFN and return predicted probabilities on X_test."""
    clf = TabPFNClassifier(n_estimators=n_estimators, seed=seed)
    clf.fit(X_train, y_train)
    return clf.predict_proba(X_test)


# ── Main ──────────────────────────────────────────────────────────────────────

def run_dataset(dataset_name):
    print(f"\n{'='*60}")
    print(f"Dataset: {dataset_name}")
    print(f"{'='*60}")

    rng = np.random.default_rng(SEED)

    X_train, y_train, X_val, y_val, X_test, y_test = load_tabred(dataset_name)
    print(f"  Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    print(f"  Features: {X_train.shape[1]}")

    # ── Grid search alpha on OOD val ─────────────────────────────────────────
    best_alpha    = 0.0
    best_val_loss = float("inf")

    for alpha in ALPHAS:
        X_aug, y_aug = augment_with_noise(X_train, y_train, alpha, rng)
        try:
            # Use N=8 for fast alpha selection
            probs_val = fit_predict(X_aug, y_aug, X_val, n_estimators=8, seed=SEED)
            loss = log_loss(y_val, probs_val)
            print(f"  alpha={alpha:.1f}  val_log_loss={loss:.4f}")
            if loss < best_val_loss:
                best_val_loss = loss
                best_alpha    = alpha
        except Exception as e:
            print(f"  alpha={alpha:.1f}  FAILED: {e}")

    print(f"  >> Best alpha: {best_alpha} (val_log_loss={best_val_loss:.4f})")

    # ── Augment train with best alpha, try N values, pick best on val ────────
    X_aug, y_aug = augment_with_noise(X_train, y_train, best_alpha, rng)

    best_n        = N_LIST[0]
    best_val_roc  = -1.0
    best_probs_test = None

    from sklearn.metrics import roc_auc_score

    for n in N_LIST:
        try:
            probs_val  = fit_predict(X_aug, y_aug, X_val,  n_estimators=n, seed=SEED)
            probs_test = fit_predict(X_aug, y_aug, X_test, n_estimators=n, seed=SEED)
            roc = roc_auc_score(y_val, probs_val[:, 1])
            print(f"  N={n}  val_ROC={roc:.4f}")
            if roc > best_val_roc:
                best_val_roc    = roc
                best_n          = n
                best_probs_test = probs_test
        except Exception as e:
            print(f"  N={n}  FAILED: {e}")

    print(f"  >> Best N: {best_n} (val_ROC={best_val_roc:.4f})")

    # ── Save ─────────────────────────────────────────────────────────────────
    result = {
        "dataset":    dataset_name,
        "probs_test": best_probs_test,   # shape (n_test, 2)
        "y_test":     y_test,
        "best_alpha": best_alpha,
        "best_n":     best_n,
        "val_roc":    best_val_roc,
    }

    safe_name = dataset_name.replace("-", "_")
    out_path  = OUT_DIR / f"probs_tabred_{safe_name}_naicl_val.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(result, f)
    print(f"  Saved: {out_path}")
    return result


def main():
    datasets = sys.argv[1:] if len(sys.argv) > 1 else DATASETS
    for ds in datasets:
        run_dataset(ds)


if __name__ == "__main__":
    main()

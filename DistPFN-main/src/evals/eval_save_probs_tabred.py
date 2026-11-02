"""
Stage 1 (GPU): Load TabReD datasets, grid-search NAICL alpha on OOD val,
save best probs to pkl for Stage 2.
"""

import sys
import pickle
import numpy as np
from pathlib import Path
from sklearn.metrics import log_loss, roc_auc_score
from tabpfn import TabPFNClassifier

DATA_ROOT = Path("/scratch/jk201/AttPFN/DistPFN-main/data/tabred")
OUT_DIR   = Path("/scratch/jk201/AttPFN/DistPFN-main/data/probs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = ["homesite-insurance", "ecom-offers", "homecredit-default"]
ALPHAS   = [0.0, 0.5, 1.0, 1.5, 2.0]
N_LIST   = [4, 8, 16, 32]
SEED     = 42


def load_tabred(dataset_name):
    root  = DATA_ROOT / dataset_name
    split = root / "splits" / "default"
    x_num = np.load(root / "x_num.npy").astype(np.float32)
    y     = np.load(root / "y.npy").astype(np.int64)
    parts = [x_num]
    for fname in ["x_cat.npy", "x_bin.npy"]:
        fpath = root / fname
        if fpath.exists():
            parts.append(np.load(fpath).astype(np.float32))
    X = np.concatenate(parts, axis=1)
    train_idx = np.load(split / "train.npy")
    val_idx   = np.load(split / "val.npy")
    test_idx  = np.load(split / "test.npy")
    return X[train_idx], y[train_idx], X[val_idx], y[val_idx], X[test_idx], y[test_idx]


def augment_with_noise(X, y, alpha, rng):
    if alpha == 0.0:
        return X, y
    noise   = rng.standard_normal(X.shape).astype(np.float32) * alpha
    X_aug   = np.concatenate([X, X + noise], axis=0)
    y_aug   = np.concatenate([y, y],         axis=0)
    return X_aug, y_aug


def fit_predict(X_train, y_train, X_test, n_estimators):
    clf = TabPFNClassifier(n_estimators=n_estimators)
    clf.fit(X_train, y_train)
    return clf.predict_proba(X_test)


def run_dataset(dataset_name):
    print(f"\n{'='*60}\nDataset: {dataset_name}\n{'='*60}")
    rng = np.random.default_rng(SEED)
    X_train, y_train, X_val, y_val, X_test, y_test = load_tabred(dataset_name)
    print(f"  Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    best_alpha, best_val_loss = 0.0, float("inf")
    for alpha in ALPHAS:
        X_aug, y_aug = augment_with_noise(X_train, y_train, alpha, rng)
        try:
            probs_val = fit_predict(X_aug, y_aug, X_val, n_estimators=8)
            loss = log_loss(y_val, probs_val)
            print(f"  alpha={alpha:.1f}  val_log_loss={loss:.4f}")
            if loss < best_val_loss:
                best_val_loss = loss
                best_alpha    = alpha
        except Exception as e:
            print(f"  alpha={alpha:.1f}  FAILED: {e}")
    print(f"  >> Best alpha: {best_alpha}")

    X_aug, y_aug = augment_with_noise(X_train, y_train, best_alpha, rng)
    best_n, best_val_roc, best_probs_test, best_probs_val = N_LIST[0], -1.0, None, None

    for n in N_LIST:
        try:
            probs_val  = fit_predict(X_aug, y_aug, X_val,  n_estimators=n)
            probs_test = fit_predict(X_aug, y_aug, X_test, n_estimators=n)
            roc = roc_auc_score(y_val, probs_val[:, 1])
            print(f"  N={n}  val_ROC={roc:.4f}")
            if roc > best_val_roc:
                best_val_roc    = roc
                best_n          = n
                best_probs_test = probs_test
                best_probs_val  = probs_val
        except Exception as e:
            print(f"  N={n}  FAILED: {e}")
    print(f"  >> Best N: {best_n} (val_ROC={best_val_roc:.4f})")

    safe_name = dataset_name.replace("-", "_")
    out_path  = OUT_DIR / f"probs_tabred_{safe_name}_naicl_val.pkl"
    with open(out_path, "wb") as f:
        pickle.dump({
            "dataset":    dataset_name,
            "probs_test": best_probs_test,
            "probs_val":  best_probs_val,
            "y_test":     y_test,
            "y_val":      y_val,
            "best_alpha": best_alpha,
            "best_n":     best_n,
            "val_roc":    best_val_roc,
        }, f)
    print(f"  Saved: {out_path}")


def main():
    datasets = sys.argv[1:] if len(sys.argv) > 1 else DATASETS
    for ds in datasets:
        run_dataset(ds)

if __name__ == "__main__":
    main()
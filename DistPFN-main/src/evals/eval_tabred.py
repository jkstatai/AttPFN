"""
Stage 2 (CPU): Load saved probs from Stage 1 pkl, apply label-shift correction,
save results CSV.

Usage:
    python eval_tabred.py tabpfn
    python eval_tabred.py distpfn_t
    python eval_tabred.py inverse_prior
"""

import sys
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score, accuracy_score, log_loss

PROBS_DIR = Path("/scratch/jk201/AttPFN/DistPFN-main/data/probs")
OUT_DIR   = Path("/scratch/jk201/AttPFN/DistPFN-main/data/results_tabred")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = ["homesite_insurance", "ecom_offers", "homecredit_default"]


def apply_correction(probs_test, probs_val, y_val, method):
    if method == "tabpfn":
        return probs_test

    elif method == "inverse_prior":
        K = probs_test.shape[1]
        target_prior = np.array([(y_val == k).mean() for k in range(K)])
        target_prior = np.clip(target_prior, 1e-8, 1.0)
        train_prior  = np.clip(probs_val.mean(axis=0), 1e-8, 1.0)
        probs_corr   = probs_test * (target_prior / train_prior)
        return probs_corr / probs_corr.sum(axis=1, keepdims=True)

    elif method == "distpfn_t":
        K      = probs_test.shape[1]
        y_pred = np.argmax(probs_val, axis=1)
        C = np.array([
            [(y_pred[y_val == j] == i).mean() if (y_val == j).sum() > 0 else 1.0 / K
             for j in range(K)]
            for i in range(K)
        ])
        mu = probs_test.mean(axis=0)
        w  = np.clip(np.linalg.lstsq(C, mu, rcond=None)[0], 1e-8, None)
        probs_corr = probs_test * w[np.newaxis, :]
        return probs_corr / probs_corr.sum(axis=1, keepdims=True)

    else:
        raise ValueError(f"Unknown method: {method}")


def evaluate_dataset(dataset_safe_name, method):
    pkl_path = PROBS_DIR / f"probs_tabred_{dataset_safe_name}_naicl_val.pkl"
    if not pkl_path.exists():
        print(f"  SKIP {dataset_safe_name}: pkl not found")
        return None

    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    probs_test = data["probs_test"]
    probs_val  = data["probs_val"]
    y_test     = data["y_test"]
    y_val      = data["y_val"]
    best_alpha = data.get("best_alpha")
    best_n     = data.get("best_n")

    probs_corr = apply_correction(probs_test, probs_val, y_val, method)
    y_pred = np.argmax(probs_corr, axis=1)
    roc    = roc_auc_score(y_test, probs_corr[:, 1])
    acc    = accuracy_score(y_test, y_pred)
    ll     = log_loss(y_test, probs_corr)

    print(f"  {dataset_safe_name}  ROC={roc:.4f}  ACC={acc:.4f}  LogLoss={ll:.4f}  alpha={best_alpha}  N={best_n}")

    return {"dataset": dataset_safe_name, "method": method,
            "roc_auc": roc, "accuracy": acc, "log_loss": ll,
            "best_alpha": best_alpha, "best_n": best_n}


def main():
    if len(sys.argv) < 2:
        print("Usage: python eval_tabred.py <method>")
        sys.exit(1)

    method = sys.argv[1]
    print(f"\nMethod: {method}\n{'='*60}")

    rows = [r for ds in DATASETS if (r := evaluate_dataset(ds, method)) is not None]
    df = pd.DataFrame(rows)
    out_path = OUT_DIR / f"tabred_{method}.csv"
    df.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")
    print(df.to_string(index=False))

if __name__ == "__main__":
    main()
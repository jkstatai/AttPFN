"""
Stage 2 (CPU): Load saved probs from Stage 1 pkl, apply label-shift correction,
save results CSV.

Usage:
    python eval_tabred.py tabpfn
    python eval_tabred.py distpfn_t
    python eval_tabred.py inverse_prior
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score, accuracy_score, log_loss

# ── Add DistPFN src to path ───────────────────────────────────────────────────
SRC_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC_DIR))

from methods.distpfn import DistPFN_T          # distpfn_t correction
from methods.inverse_prior import InversePrior  # inverse_prior correction

# ── Config ────────────────────────────────────────────────────────────────────
PROBS_DIR  = Path("/Users/justinkao/Desktop/Projects/TabShift/DistPFN-main/data/probs")
OUT_DIR    = Path("/Users/justinkao/Desktop/Projects/TabShift/DistPFN-main/data/results_tabred")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = ["homesite_insurance", "ecom_offers", "homecredit_default"]
MC_K     = 32   # Monte Carlo samples for distpfn_t (kept for consistency)


# ── Correction ────────────────────────────────────────────────────────────────

def apply_correction(probs, y_test, method):
    """
    Apply label-shift correction to raw TabPFN probs.
    Returns corrected probs (shape: n_test x n_classes).
    """
    if method == "tabpfn":
        return probs  # no correction

    elif method == "inverse_prior":
        ip = InversePrior()
        return ip.fit_transform(probs)

    elif method == "distpfn_t":
        dp = DistPFN_T(mc_k=MC_K)
        return dp.fit_transform(probs)

    else:
        raise ValueError(f"Unknown method: {method}")


# ── Evaluate ──────────────────────────────────────────────────────────────────

def evaluate_dataset(dataset_safe_name, method):
    pkl_path = PROBS_DIR / f"probs_tabred_{dataset_safe_name}_naicl_val.pkl"
    if not pkl_path.exists():
        print(f"  SKIP {dataset_safe_name}: pkl not found at {pkl_path}")
        return None

    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    probs_raw = data["probs_test"]  # (n_test, 2)
    y_test    = data["y_test"]
    best_alpha = data.get("best_alpha", None)
    best_n     = data.get("best_n", None)

    probs_corr = apply_correction(probs_raw, y_test, method)

    y_pred = np.argmax(probs_corr, axis=1)
    roc    = roc_auc_score(y_test, probs_corr[:, 1])
    acc    = accuracy_score(y_test, y_pred)
    ll     = log_loss(y_test, probs_corr)

    print(f"  {dataset_safe_name}  ROC={roc:.4f}  ACC={acc:.4f}  LogLoss={ll:.4f}  "
          f"alpha={best_alpha}  N={best_n}")

    return {
        "dataset":    dataset_safe_name,
        "method":     method,
        "roc_auc":    roc,
        "accuracy":   acc,
        "log_loss":   ll,
        "best_alpha": best_alpha,
        "best_n":     best_n,
    }


def main():
    if len(sys.argv) < 2:
        print("Usage: python eval_tabred.py <method>")
        print("  method: tabpfn | distpfn_t | inverse_prior")
        sys.exit(1)

    method = sys.argv[1]
    print(f"\nMethod: {method}")
    print("=" * 60)

    rows = []
    for ds in DATASETS:
        result = evaluate_dataset(ds, method)
        if result is not None:
            rows.append(result)

    df = pd.DataFrame(rows)
    out_path = OUT_DIR / f"tabred_{method}.csv"
    df.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()

"""
Stage 1 (GPU): Class-conditional feature-shift structured correction for TableShift.

Differences from eval_save_probs_tableshift_2set_testcorr.py:
  - Uses ConditionalShiftRatio (class-conditional density ratio) instead of mean shift
  - Splits ood_validation into adaptation (50%) + calibration (50%)
  - Saves per-sample delta (not a single shift_dir vector)
  - alpha_grid = [0.0, 0.25, 0.5, 0.75, 1.0] (strength of ratio correction)

Usage:
    DATASET=diabetes_readmission python -m src.evals.eval_save_probs_tableshift_structured
    DATASET=college_scorecard    python -m src.evals.eval_save_probs_tableshift_structured

Saves: probs_tableshift_{DATASET}_joint_val.pkl
"""

import os, pickle, warnings
import numpy as np
import pandas as pd
from scipy.special import logit, expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split

warnings.filterwarnings("ignore")

from tabpfn import TabPFNClassifier
from tableshift import get_dataset

# ── Config ────────────────────────────────────────────────────────────────────
DATASET       = os.environ.get("DATASET", "diabetes_readmission")
CACHE_DIR     = "/scratch/jk201/tableshift_cache"
SAVE_PATH     = f"/scratch/jk201/AttPFN/DistPFN-main/probs_tableshift_{DATASET}_joint_val.pkl"
ALPHA_GRID    = [0.0, 0.25, 0.5, 0.75, 1.0]
MAX_TRAIN     = 50000
ADAPT_FRAC    = 0.5   # fraction of ood_val used for adaptation (rest for Stage 2 calibration)
SEED          = 42
EPS           = 1e-7

print(f"DATASET={DATASET}")
print(f"Loading {DATASET} from TableShift...")

dset = get_dataset(DATASET, cache_dir=CACHE_DIR)

X_train, y_train, _, _ = dset.get_pandas("train")
X_val,   y_val,   _, _ = dset.get_pandas("ood_validation")
X_test,  y_test,  _, _ = dset.get_pandas("ood_test")
X_iid,   y_iid,   _, _ = dset.get_pandas("id_test")

META_COLS = ["_split"]
feat_cols = [c for c in X_train.columns if c not in META_COLS]

X_train_np = X_train[feat_cols].fillna(0.0).values.astype(np.float32)
X_val_np   = X_val[feat_cols].fillna(0.0).values.astype(np.float32)
X_test_np  = X_test[feat_cols].fillna(0.0).values.astype(np.float32)
X_iid_np   = X_iid[feat_cols].fillna(0.0).values.astype(np.float32)
y_train_np = y_train.values.astype(int)
y_val_np   = y_val.values.astype(int)
y_test_np  = y_test.values.astype(int)
y_iid_np   = y_iid.values.astype(int)

print(f"Train:    n={len(y_train_np)}, pos rate={y_train_np.mean():.3f}")
print(f"OOD val:  n={len(y_val_np)},  pos rate={y_val_np.mean():.3f}")
print(f"OOD test: n={len(y_test_np)}, pos rate={y_test_np.mean():.3f}")
print(f"IID test: n={len(y_iid_np)},  pos rate={y_iid_np.mean():.3f}")

# ── Split ood_val into adapt (for density ratio) and calib (for Stage 2) ──────
adapt_idx, calib_idx = train_test_split(
    np.arange(len(y_val_np)),
    train_size=ADAPT_FRAC,
    random_state=SEED,
    stratify=y_val_np
)
X_adapt, y_adapt = X_val_np[adapt_idx], y_val_np[adapt_idx]
X_calib, y_calib = X_val_np[calib_idx], y_val_np[calib_idx]
print(f"Adaptation split: n={len(y_adapt)}, pos={y_adapt.mean():.3f}")
print(f"Calibration split: n={len(y_calib)}, pos={y_calib.mean():.3f}")

# ── Subsample train if too large for TabPFN ──────────────────────────────────
if len(X_train_np) > MAX_TRAIN:
    rng = np.random.RandomState(SEED)
    idx = rng.choice(len(X_train_np), MAX_TRAIN, replace=False)
    X_train_fit = X_train_np[idx]
    y_train_fit = y_train_np[idx]
    print(f"Subsampled train: {len(X_train_np)} -> {MAX_TRAIN}")
else:
    X_train_fit = X_train_np
    y_train_fit = y_train_np

# ── ConditionalShiftRatio ─────────────────────────────────────────────────────
def balanced_weights(d):
    counts = np.bincount(d, minlength=2)
    return len(d) / (2.0 * counts[d])


class ConditionalShiftRatio:
    """Estimate log[p_target(x|c)/p_source(x|c)] for c in {0,1}.

    Returns per-sample delta = log_ratio_class1 - log_ratio_class0.
    Uses HistGradientBoostingClassifier (handles NaN, fast).
    """
    def __init__(self, folds=3, source_cap=15000, ratio_clip=10.0, seed=42):
        self.folds = folds
        self.source_cap = source_cap
        self.ratio_clip = ratio_clip
        self.seed = seed

    def fit(self, X_source, y_source, X_adapt, y_adapt):
        rng = np.random.default_rng(self.seed)
        self.models_ = {}
        for cls in (0, 1):
            si = np.flatnonzero(y_source == cls)
            ai = np.flatnonzero(y_adapt == cls)
            if min(len(si), len(ai)) < 5:
                print(f"  Warning: class {cls} has too few adapt samples ({len(ai)}), skipping ratio for this class")
                self.models_[cls] = None
                continue
            if len(si) > self.source_cap:
                si = rng.choice(si, self.source_cap, replace=False)
            X = np.vstack((X_source[si], X_adapt[ai]))
            d = np.r_[np.zeros(len(si), int), np.ones(len(ai), int)]
            n_folds = min(self.folds, len(si), len(ai))
            cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=self.seed + cls)
            members = []
            for k, (tr, ca) in enumerate(cv.split(X, d)):
                tree = HistGradientBoostingClassifier(
                    max_iter=100, learning_rate=0.05, max_leaf_nodes=7,
                    max_depth=3, max_bins=64,
                    min_samples_leaf=max(10, len(tr) // 20),
                    l2_regularization=10.0, early_stopping=False,
                    random_state=self.seed + 100 * cls + k,
                )
                tree.fit(X[tr], d[tr], sample_weight=balanced_weights(d[tr]))
                z_ca = logit(np.clip(tree.predict_proba(X[ca])[:, 1], EPS, 1 - EPS))
                cal = LogisticRegression(C=1.0, solver='lbfgs', max_iter=2000)
                cal.fit(z_ca.reshape(-1, 1), d[ca], sample_weight=balanced_weights(d[ca]))
                members.append((tree, cal))
            self.models_[cls] = members
        return self

    def predict_delta(self, X):
        """Returns per-sample delta = log_ratio_class1 - log_ratio_class0."""
        log_ratios = []
        for cls in (0, 1):
            members = self.models_.get(cls)
            if members is None:
                log_ratios.append(np.zeros(len(X)))
                continue
            preds = []
            for tree, cal in members:
                z = logit(np.clip(tree.predict_proba(X)[:, 1], EPS, 1 - EPS))
                preds.append(cal.predict_proba(z.reshape(-1, 1))[:, 1])
            d = np.clip(np.mean(preds, axis=0), EPS, 1 - EPS)
            log_ratios.append(np.clip(logit(d), -np.log(self.ratio_clip), np.log(self.ratio_clip)))
        return log_ratios[1] - log_ratios[0]


print("\nFitting ConditionalShiftRatio on adaptation data...")
ratio_model = ConditionalShiftRatio(seed=SEED)
ratio_model.fit(X_train_fit, y_train_fit, X_adapt, y_adapt)

# Per-sample delta for each split
delta_calib = ratio_model.predict_delta(X_calib)
delta_test  = ratio_model.predict_delta(X_test_np)
delta_iid   = ratio_model.predict_delta(X_iid_np)

print(f"Delta stats (calib): mean={delta_calib.mean():.4f}, std={delta_calib.std():.4f}")
print(f"Delta stats (test):  mean={delta_test.mean():.4f}, std={delta_test.std():.4f}")

# ── Fit TabPFN on train ───────────────────────────────────────────────────────
print("\nFitting TabPFN on X_train...")
clf = TabPFNClassifier(device="cuda")
clf.fit(X_train_fit, y_train_fit)
print("TabPFN fitted.")

# ── Predict base probs (alpha=0, no correction) ───────────────────────────────
p_calib_base = clf.predict_proba(X_calib)
p_test_base  = clf.predict_proba(X_test_np)
p_iid_base   = clf.predict_proba(X_iid_np)

# ── Grid search over alpha (strength of correction) ──────────────────────────
# For each alpha: p_corrected = sigmoid(logit(p) + alpha * delta)
results = {}

print(f"\n{'alpha':>6}  {'calib_ROC':>10}  {'calib_CE':>10}")
print("-" * 32)

best_alpha   = 0.0
best_val_roc = -1.0

for alpha in ALPHA_GRID:
    def apply_delta(p, delta, a):
        """Apply delta correction to probs: logit(p) + a * delta."""
        logit_p = np.log(np.clip(p[:, 1], EPS, 1)) - np.log(np.clip(p[:, 0], EPS, 1))
        q = expit(logit_p + a * delta)
        return np.column_stack((1 - q, q))

    p_calib_corr = apply_delta(p_calib_base, delta_calib, alpha)
    p_test_corr  = apply_delta(p_test_base,  delta_test,  alpha)
    p_iid_corr   = apply_delta(p_iid_base,   delta_iid,   alpha)

    calib_roc = roc_auc_score(y_calib, p_calib_corr[:, 1])
    calib_ce  = log_loss(y_calib, p_calib_corr)

    print(f"{alpha:>6.2f}  {calib_roc:>10.4f}  {calib_ce:>10.4f}")

    results[alpha] = {
        "p_val":  p_calib_corr,
        "p_test": p_test_corr,
        "p_iid":  p_iid_corr,
        "val_roc": calib_roc,
        "val_ce":  calib_ce,
    }

    if calib_roc > best_val_roc:
        best_val_roc = calib_roc
        best_alpha   = alpha

print(f"\nBest alpha (by calib ROC): {best_alpha}  (calib_ROC={best_val_roc:.4f})")

# ── Save ──────────────────────────────────────────────────────────────────────
save_obj = {
    "dataset":          DATASET,
    "results":          results,
    "best_alpha":       best_alpha,
    "y_val":            y_calib,       # Stage 2 uses this as "val"
    "y_test":           y_test_np,
    "y_iid":            y_iid_np,
    "alpha_grid":       ALPHA_GRID,
    "feat_cols":        feat_cols,
    "train_pos_rate":   float(y_train_fit.mean()),
    "adapt_idx":        adapt_idx,
    "calib_idx":        calib_idx,
    "delta_calib":      delta_calib,
    "delta_test":       delta_test,
    "delta_iid":        delta_iid,
    "method_family":    "structured_ratio",
    # Save features for joint_shift (Stage 1b needs these)
    "X_val":            X_calib,
    "X_test":           X_test_np,
    "X_source":         X_train_fit,
    "y_source":         y_train_fit,
}

os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
with open(SAVE_PATH, "wb") as f:
    pickle.dump(save_obj, f)

print(f"\nSaved to {SAVE_PATH}")

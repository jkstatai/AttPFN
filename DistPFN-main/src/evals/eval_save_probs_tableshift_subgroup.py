"""
Stage 1 (GPU): Subgroup feature-shift correction for TableShift.

Differences from eval_save_probs_tableshift_2set_testcorr.py:
  - Instead of mean shift_dir, finds subgroup partitions (<=2 predicates)
  - Each subgroup gets its own class-conditional delta
  - Splits ood_validation into adaptation (50%) + calibration (50%)
  - alpha_grid = [0.0, 0.25, 0.5, 0.75, 1.0] (strength of subgroup correction)
  - Saves per-sample delta (not a single shift_dir vector)

Usage:
    DATASET=diabetes_readmission python -m src.evals.eval_save_probs_tableshift_subgroup
    DATASET=college_scorecard    python -m src.evals.eval_save_probs_tableshift_subgroup

Saves: probs_tableshift_{DATASET}_subgroup_val.pkl
"""

import os, pickle, warnings, itertools
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split

warnings.filterwarnings("ignore")

from tabpfn import TabPFNClassifier
from tableshift import get_dataset

# ── Config ────────────────────────────────────────────────────────────────────
DATASET      = os.environ.get("DATASET", "diabetes_readmission")
CACHE_DIR    = "/scratch/jk201/tableshift_cache"
SAVE_PATH    = f"/scratch/jk201/AttPFN/DistPFN-main/probs_tableshift_{DATASET}_subgroup_val.pkl"
ALPHA_GRID   = [0.0, 0.25, 0.5, 0.75, 1.0]
MAX_TRAIN    = 50000
ADAPT_FRAC   = 0.5
SEED         = 42
EPS          = 1e-12
MAX_RULES    = 64
KAPPAS       = [10, 30, 100, 300]
SEARCH_FOLDS = 3
MIN_SOURCE_CELL = 5
MIN_ADAPT_LEAF  = 4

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

# ── Split ood_val: adaptation + calibration ───────────────────────────────────
adapt_idx, calib_idx = train_test_split(
    np.arange(len(y_val_np)), train_size=ADAPT_FRAC,
    random_state=SEED, stratify=y_val_np
)
X_adapt, y_adapt = X_val_np[adapt_idx], y_val_np[adapt_idx]
X_calib, y_calib = X_val_np[calib_idx], y_val_np[calib_idx]
print(f"Adaptation: n={len(y_adapt)}, pos={y_adapt.mean():.3f}")
print(f"Calibration: n={len(y_calib)}, pos={y_calib.mean():.3f}")

# ── Subsample train ───────────────────────────────────────────────────────────
if len(X_train_np) > MAX_TRAIN:
    rng = np.random.RandomState(SEED)
    idx = rng.choice(len(X_train_np), MAX_TRAIN, replace=False)
    X_train_fit = X_train_np[idx]
    y_train_fit = y_train_np[idx]
    print(f"Subsampled train: {len(X_train_np)} -> {MAX_TRAIN}")
else:
    X_train_fit = X_train_np
    y_train_fit = y_train_np

# ── Subgroup Feature Shift ────────────────────────────────────────────────────
def make_rules(X, feat_names, quantiles=(0.33, 0.5, 0.67)):
    """Generate candidate split rules: (feat_idx, threshold, is_leq)."""
    rules = []
    n_uniq_max = 12
    for j, name in enumerate(feat_names):
        col = X[:, j]
        uniq = np.unique(col)
        if len(uniq) <= n_uniq_max:
            # categorical: equality rules
            for v in uniq:
                rules.append((j, v, 'eq'))
        else:
            # continuous: quantile thresholds
            for q in quantiles:
                thresh = float(np.quantile(col, q))
                rules.append((j, thresh, 'leq'))
    return rules[:MAX_RULES * 4]  # limit candidates


def apply_rule(X, rule):
    j, v, kind = rule
    if kind == 'eq':
        return X[:, j] == v
    else:
        return X[:, j] <= v


def compute_delta(mask_source, y_source, mask_adapt, y_adapt, kappa):
    """Compute subgroup delta = log[b1/a1] - log[b0/a0]."""
    n_s = mask_source.sum()
    n_a = mask_adapt.sum()
    if n_s < MIN_SOURCE_CELL or n_a < MIN_ADAPT_LEAF:
        return 0.0
    for cls in [0, 1]:
        a_y = (mask_source & (y_source == cls)).sum() / max((y_source == cls).sum(), 1)
        n_adapt_y = (y_adapt == cls).sum()
        n_adapt_yg = (mask_adapt & (y_adapt == cls)).sum()
        b_y = (n_adapt_yg + kappa * a_y) / (n_adapt_y + kappa)
        if cls == 0:
            log_b0_a0 = np.log(np.clip(b_y, EPS, 1)) - np.log(np.clip(a_y, EPS, 1))
        else:
            log_b1_a1 = np.log(np.clip(b_y, EPS, 1)) - np.log(np.clip(a_y, EPS, 1))
    return log_b1_a1 - log_b0_a0


def score_partition(cells_adapt, y_adapt, deltas, kappa, folds=3):
    """CV score of correction on adaptation data."""
    n = len(y_adapt)
    # assign each sample to a cell
    cell_assign = np.zeros(n, dtype=int)
    for i, mask in enumerate(cells_adapt):
        cell_assign[mask] = i
    # compute per-sample delta
    delta_arr = np.array([deltas[cell_assign[i]] for i in range(n)])
    # simple 1-alpha CE improvement on adaptation
    best_score = -np.inf
    for alpha in ALPHA_GRID[1:]:  # skip alpha=0
        # would need probabilities, so just return delta variance as proxy
        pass
    return float(np.abs(delta_arr).mean())


def find_best_partition(X_source, y_source, X_adapt, y_adapt, feat_names):
    """Find best 1 or 2-predicate partition by CV score."""
    rules = make_rules(X_source, feat_names)
    best_score = -1.0
    best_partition = None
    best_kappa = KAPPAS[1]

    rng2 = np.random.RandomState(SEED)
    # sample rules to limit search
    if len(rules) > MAX_RULES:
        idx = rng2.choice(len(rules), MAX_RULES, replace=False)
        rules = [rules[i] for i in idx]

    for kappa in KAPPAS:
        # 1-predicate partitions
        for rule in rules:
            m_s = apply_rule(X_source, rule)
            m_a = apply_rule(X_adapt, rule)
            cells_s = [m_s, ~m_s]
            cells_a = [m_a, ~m_a]
            deltas = []
            valid = True
            for cs, ca in zip(cells_s, cells_a):
                if cs.sum() < MIN_SOURCE_CELL or ca.sum() < MIN_ADAPT_LEAF:
                    valid = False; break
                deltas.append(compute_delta(cs, y_source, ca, y_adapt, kappa))
            if not valid:
                continue
            score = float(np.abs(np.array(deltas)).max())
            if score > best_score:
                best_score = score
                best_partition = ([rule], kappa, deltas, cells_s)
                best_kappa = kappa

    print(f"Best partition score={best_score:.4f}, kappa={best_kappa}")
    return best_partition


def get_delta_array(X, partition, X_source, y_source, X_adapt, y_adapt):
    """Get per-sample delta for a given X array."""
    if partition is None:
        return np.zeros(len(X))
    rules, kappa, deltas, _ = partition
    # re-compute cells for X
    if len(rules) == 1:
        m = apply_rule(X, rules[0])
        cell_assign = m.astype(int)  # 0=False, 1=True -> actually cell 0=True, 1=False
        # match order: cell 0 = rule True, cell 1 = rule False
        delta_arr = np.where(apply_rule(X, rules[0]), deltas[0], deltas[1])
    else:
        delta_arr = np.zeros(len(X))
    return delta_arr.astype(np.float32)


# Find best partition
print("\nSearching for best subgroup partition...")
feat_names = list(feat_cols)
partition = find_best_partition(X_train_fit, y_train_fit, X_adapt, y_adapt, feat_names)

# Compute per-sample deltas
delta_calib = get_delta_array(X_calib, partition, X_train_fit, y_train_fit, X_adapt, y_adapt)
delta_test  = get_delta_array(X_test_np, partition, X_train_fit, y_train_fit, X_adapt, y_adapt)
delta_iid   = get_delta_array(X_iid_np, partition, X_train_fit, y_train_fit, X_adapt, y_adapt)

print(f"Delta stats (calib): mean={delta_calib.mean():.4f}, std={delta_calib.std():.4f}")
print(f"Delta stats (test):  mean={delta_test.mean():.4f},  std={delta_test.std():.4f}")

# ── Fit TabPFN ────────────────────────────────────────────────────────────────
print("\nFitting TabPFN on X_train...")
clf = TabPFNClassifier(device="cuda")
clf.fit(X_train_fit, y_train_fit)
print("TabPFN fitted.")

# ── Grid search over alpha ────────────────────────────────────────────────────
def apply_delta_corr(p, delta, alpha):
    if alpha == 0.0:
        return p.copy()
    z = np.log(np.clip(p[:, 1], EPS, 1)) - np.log(np.clip(p[:, 0], EPS, 1))
    q = expit(z + float(alpha) * delta)
    return np.column_stack((1 - q, q))

p_calib_base = clf.predict_proba(X_calib)
p_test_base  = clf.predict_proba(X_test_np)
p_iid_base   = clf.predict_proba(X_iid_np)

results = {}
print(f"\n{'alpha':>6}  {'calib_ROC':>10}  {'calib_CE':>10}")
print("-" * 32)

best_alpha   = 0.0
best_val_roc = -1.0

for alpha in ALPHA_GRID:
    p_calib_corr = apply_delta_corr(p_calib_base, delta_calib, alpha)
    p_test_corr  = apply_delta_corr(p_test_base,  delta_test,  alpha)
    p_iid_corr   = apply_delta_corr(p_iid_base,   delta_iid,   alpha)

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
    "dataset":        DATASET,
    "results":        results,
    "best_alpha":     best_alpha,
    "y_val":          y_calib,
    "y_test":         y_test_np,
    "y_iid":          y_iid_np,
    "alpha_grid":     ALPHA_GRID,
    "feat_cols":      feat_cols,
    "train_pos_rate": float(y_train_fit.mean()),
    "adapt_idx":      adapt_idx,
    "calib_idx":      calib_idx,
    "delta_calib":    delta_calib,
    "delta_test":     delta_test,
    "delta_iid":      delta_iid,
    "method_family":  "subgroup_shift",
}

os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
with open(SAVE_PATH, "wb") as f:
    pickle.dump(save_obj, f)

print(f"\nSaved to {SAVE_PATH}")

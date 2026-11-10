"""
Stage 2 (CPU): Evaluate test-time correction results for diabetes_readmission.

Loads probs_tableshift_diabetes_testcorr_val.pkl produced by Stage 1,
selects best alpha by val ROC, and reports test metrics.

Also applies inverse_prior and distpfn_t corrections on top of best-alpha probs.

Usage:
    METHOD=tabpfn       python -m src.evals.eval_tableshift_diabetes_testcorr
    METHOD=inverse_prior python -m src.evals.eval_tableshift_diabetes_testcorr
    METHOD=distpfn_t    python -m src.evals.eval_tableshift_diabetes_testcorr
"""

import os, pickle
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss, accuracy_score
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression

def cross_entropy(p, q):
    return -np.sum(p * np.log(np.clip(q, 1e-12, 1.0)))

def softmax_temperature(x, T):
    if x.ndim == 1:
        x = x / T
        x = x - x.max()
        e = np.exp(x)
        return e / e.sum()
    else:
        x = x / T
        x = x - x.max(axis=1, keepdims=True)
        e = np.exp(x)
        return e / e.sum(axis=1, keepdims=True)

LOAD_PATH = "/scratch/jk201/AttPFN/DistPFN-main/probs_tableshift_diabetes_testcorr_val.pkl"
OUT_DIR   = "/scratch/jk201/AttPFN/DistPFN-main/results"
METHOD    = os.environ.get("METHOD", "tabpfn")

os.makedirs(OUT_DIR, exist_ok=True)

# ── Load saved probs ──────────────────────────────────────────────────────────
with open(LOAD_PATH, "rb") as f:
    obj = pickle.load(f)

results    = obj["results"]     # alpha -> {p_val, p_test, val_roc, val_ce}
best_alpha = obj["best_alpha"]
y_val      = obj["y_val"]
y_test     = obj["y_test"]
alpha_grid = obj["alpha_grid"]

print(f"METHOD={METHOD}")
print(f"Best alpha (val ROC): {best_alpha}")
print(f"All alphas: {alpha_grid}\n")

# ── Print full alpha grid for reference ──────────────────────────────────────
print(f"{'alpha':>6}  {'val_ROC':>8}  {'val_CE':>8}")
print("-" * 30)
for alpha in alpha_grid:
    r = results[alpha]
    print(f"{alpha:>6.2f}  {r['val_roc']:>8.4f}  {r['val_ce']:>8.4f}")
print()

# ── Helper: apply post-hoc correction ────────────────────────────────────────
def apply_correction(p, y_tr_pos_rate, method, p_val_for_fit=None, y_val_for_fit=None):
    """Apply label-shift or temperature correction to probabilities."""
    if method == "tabpfn":
        return p

    p0, p1 = p[:, 0], p[:, 1]

    if method == "inverse_prior":
        # Divide by train prior, renormalize
        prior_train = np.array([1 - y_tr_pos_rate, y_tr_pos_rate])
        p_adj = p / (prior_train + 1e-12)
        p_adj = p_adj / p_adj.sum(axis=1, keepdims=True)
        return p_adj

    if method == "distpfn_t":
        # DistPFN-T: posterior adjustment via temperature scaling
        # Matches the original eval_tableshift_diabetes.py implementation
        y_prior_train = np.array([1 - y_tr_pos_rate, y_tr_pos_rate])
        P_test_avg = p.mean(axis=0)
        tau        = cross_entropy(P_test_avg, y_prior_train)
        P_test_adj = softmax_temperature(P_test_avg, T=tau)
        adjusted   = (p * P_test_adj) / (y_prior_train + 1e-8)
        return adjusted / adjusted.sum(axis=1, keepdims=True)

    if method == "platt_scaling":
        # Platt scaling: fit logistic regression on val logits
        z_val  = np.log(p_val_for_fit[:, 1] / (p_val_for_fit[:, 0] + 1e-12)).reshape(-1, 1)
        z_test = np.log(p[:, 1] / (p[:, 0] + 1e-12)).reshape(-1, 1)
        lr = LogisticRegression(C=1e10, solver='lbfgs', max_iter=1000)
        lr.fit(z_val, y_val_for_fit)
        return lr.predict_proba(z_test)

    if method in ("distpfn_residual_platt", "distpfn_residual_beta", "distpfn_residual_rbf"):
        from scipy.special import expit, logit
        from scipy.optimize import minimize
        from sklearn.model_selection import StratifiedKFold

        if p_val_for_fit is None or y_val_for_fit is None:
            raise ValueError(f"{method} requires validation probabilities and labels")

        y_fit = np.asarray(y_val_for_fit, dtype=int).ravel()
        eps = 1e-7

        # Step 1: Apply DistPFN-T correction to both val and test
        q_val = apply_correction(p_val_for_fit, y_tr_pos_rate, "distpfn_t")[:, 1]
        q     = apply_correction(p, y_tr_pos_rate, "distpfn_t")[:, 1]

        z_val = logit(np.clip(q_val, eps, 1 - eps))
        z     = logit(np.clip(q,     eps, 1 - eps))

        # Step 2: Construct residual calibration features (standardized on val)
        mu = z_val.mean()
        sd = max(z_val.std(), 1e-6)
        u_val = (z_val - mu) / sd
        u     = (z     - mu) / sd

        features_val = [u_val]
        features     = [u]

        if method == "distpfn_residual_beta":
            # Extra nonlinear feature for Beta calibration
            b_val = np.log(np.clip(q_val * (1 - q_val), eps, None))
            b     = np.log(np.clip(q     * (1 - q),     eps, None))
            bmu = b_val.mean(); bsd = max(b_val.std(), 1e-6)
            features_val.append((b_val - bmu) / bsd)
            features.append(    (b     - bmu) / bsd)

        elif method == "distpfn_residual_rbf":
            # Gaussian RBF basis: flexible nonlinear calibration
            knots = np.quantile(u_val, [0.1, 0.3, 0.5, 0.7, 0.9])
            width = max(float(np.median(np.diff(knots))), 0.35)
            for knot in knots:
                features_val.append(np.exp(-0.5 * ((u_val - knot) / width)**2))
                features.append(    np.exp(-0.5 * ((u     - knot) / width)**2))

        X_val = np.column_stack([np.ones(len(z_val))] + features_val)
        X     = np.column_stack([np.ones(len(z))]     + features)

        # Step 3: Fit additive residual: logit(p_final) = z_distpfn_t + X @ theta
        # theta=0 exactly recovers DistPFN-T
        reg = np.ones(X_val.shape[1])
        reg[0] = 0.05  # lightly regularize intercept

        def fit_residual(X_train, z_train, y_train, lam):
            def objective(theta):
                eta  = z_train + X_train @ theta
                loss = np.mean(np.logaddexp(0.0, eta) - y_train * eta)
                pen  = 0.5 * lam * np.sum(reg * theta**2)
                grad = X_train.T @ (expit(eta) - y_train) / len(y_train) + lam * reg * theta
                return loss + pen, grad
            opt = minimize(objective, np.zeros(X_train.shape[1]),
                           jac=True, method="L-BFGS-B", options={"maxiter": 400})
            return opt.x

        # Step 4: Select regularization via CV (fall back to DistPFN-T if no improvement)
        counts   = np.bincount(y_fit, minlength=2)
        n_splits = min(5, int(counts.min()))
        best_lam = None
        best_ce  = log_loss(y_fit, np.clip(q_val, eps, 1 - eps))

        if n_splits >= 2:
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            for lam in (0.0, 0.0001, 0.001, 0.01, 0.1):
                oof = np.empty_like(q_val)
                for tr, va in cv.split(X_val, y_fit):
                    theta  = fit_residual(X_val[tr], z_val[tr], y_fit[tr], lam)
                    oof[va] = expit(z_val[va] + X_val[va] @ theta)
                ce = log_loss(y_fit, np.clip(oof, eps, 1 - eps))
                if ce < best_ce - 1e-6:
                    best_ce  = ce
                    best_lam = lam

        # No CV improvement: retain DistPFN-T
        if best_lam is None:
            return np.column_stack((1 - q, q))

        # Step 5: Refit on all val observations
        theta  = fit_residual(X_val, z_val, y_fit, best_lam)
        q_corr = expit(z + X @ theta)
        return np.column_stack((1 - q_corr, q_corr))

    raise ValueError(f"Unknown method: {method}")

TRAIN_POS_RATE = 0.424  # fixed from dataset stats

# ── Evaluate using best alpha ─────────────────────────────────────────────────
p_val_base  = results[best_alpha]["p_val"]
p_test_base = results[best_alpha]["p_test"]

p_val_corr  = apply_correction(p_val_base,  TRAIN_POS_RATE, METHOD,
                               p_val_for_fit=p_val_base, y_val_for_fit=y_val)
p_test_corr = apply_correction(p_test_base, TRAIN_POS_RATE, METHOD,
                               p_val_for_fit=p_val_base, y_val_for_fit=y_val)

val_roc  = roc_auc_score(y_val,  p_val_corr[:, 1])
val_ce   = log_loss(y_val,  p_val_corr)

# ── Find optimal threshold on val ────────────────────────────────────────────
thresholds  = np.arange(0.30, 0.70, 0.001)
best_thresh = max(thresholds, key=lambda t: accuracy_score(y_val, p_val_corr[:, 1] >= t))
val_acc     = accuracy_score(y_val,  p_val_corr[:, 1] >= best_thresh)

print(f"Best threshold (val ACC): {best_thresh:.3f}")

test_roc = roc_auc_score(y_test, p_test_corr[:, 1])
test_ce  = log_loss(y_test, p_test_corr)
test_acc = accuracy_score(y_test, p_test_corr[:, 1] >= best_thresh)  # use val threshold on test

print(f"=== METHOD={METHOD}, best_alpha={best_alpha} ===")
print(f"Val  ROC={val_roc:.4f}  CE={val_ce:.4f}  ACC={val_acc:.4f}")
print(f"Test ROC={test_roc:.4f}  CE={test_ce:.4f}  ACC={test_acc:.4f}")

# ── Also show alpha=0 baseline for comparison ─────────────────────────────────
p_val_base0  = results[0.0]["p_val"]
p_test_base0 = results[0.0]["p_test"]
p_val_corr0  = apply_correction(p_val_base0,  TRAIN_POS_RATE, METHOD,
                                p_val_for_fit=p_val_base0, y_val_for_fit=y_val)
p_test_corr0 = apply_correction(p_test_base0, TRAIN_POS_RATE, METHOD,
                                p_val_for_fit=p_val_base0, y_val_for_fit=y_val)

baseline_val_roc  = roc_auc_score(y_val,  p_val_corr0[:, 1])
baseline_test_roc = roc_auc_score(y_test, p_test_corr0[:, 1])
print(f"\nBaseline (alpha=0): val_ROC={baseline_val_roc:.4f}  test_ROC={baseline_test_roc:.4f}")
print(f"Delta ROC (test): {test_roc - baseline_test_roc:+.4f}")

# ── Save CSV ──────────────────────────────────────────────────────────────────
row = {
    "dataset":    "diabetes_readmission",
    "method":     f"testcorr_{METHOD}",
    "best_alpha": best_alpha,
    "val_roc":    round(val_roc,  4),
    "val_ce":     round(val_ce,   4),
    "val_acc":    round(val_acc,  4),
    "best_thresh": round(best_thresh, 3),
    "test_roc":   round(test_roc, 4),
    "test_ce":    round(test_ce,  4),
    "test_acc":   round(test_acc, 4),
    "baseline_test_roc": round(baseline_test_roc, 4),
    "delta_roc":  round(test_roc - baseline_test_roc, 4),
}

out_path = os.path.join(OUT_DIR, f"tableshift_diabetes_testcorr_{METHOD}.csv")
pd.DataFrame([row]).to_csv(out_path, index=False)
print(f"\nSaved: {out_path}")
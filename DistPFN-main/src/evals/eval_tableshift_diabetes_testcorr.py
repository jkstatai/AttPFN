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

    if method == "response_transport":
        import hashlib
        import warnings
        from scipy.optimize import minimize as _rt_minimize
        from scipy.special import expit, softmax as _rt_softmax
        from sklearn.linear_model import LogisticRegression as _RTLogisticRegression
        from sklearn.model_selection import StratifiedKFold
        from sklearn.preprocessing import StandardScaler

        eps = 1e-12

        def check_probs(a):
            a = np.asarray(a, dtype=float)
            if a.ndim != 2 or a.shape[1] != 2 or len(a) == 0:
                raise ValueError("Probabilities must have shape (n, 2).")
            if not np.isfinite(a).all() or (a < 0).any() or (a > 1).any():
                raise ValueError("Invalid probabilities.")
            if not np.allclose(a.sum(axis=1), 1, atol=1e-6, rtol=1e-6):
                raise ValueError("Probability rows must sum to one.")
            return a

        def identify(a, candidates):
            matches = [key for key, value in candidates if a is value]
            if len(matches) == 1:
                return matches[0]
            matches = [key for key, value in candidates
                       if np.shape(a) == np.shape(value) and np.array_equal(a, value)]
            if len(matches) != 1:
                raise ValueError("Pass the original results[alpha]['p_val'] or results[alpha]['p_test'] array.")
            return matches[0]

        def logits(a):
            return (np.log(np.clip(a[:, 1], eps, 1)) - np.log(np.clip(a[:, 0], eps, 1)))

        def losses(y, q):
            q = np.clip(q, eps, 1 - eps)
            return -y * np.log(q) - (1 - y) * np.log1p(-q)

        if p_val_for_fit is None or y_val_for_fit is None:
            raise ValueError("response_transport requires validation data.")

        alphas = sorted(list(alpha_grid), key=float)

        base  = identify(p_val_for_fit, [(a, results[a]["p_val"]) for a in alphas])
        split = identify(p,             [(s, results[base][f"p_{s}"]) for s in ("val", "test")])

        pv = check_probs(p_val_for_fit)
        pt = check_probs(results[base]["p_test"])
        y  = np.asarray(y_val_for_fit).reshape(-1).astype(np.int64)

        if len(np.unique(y)) != 2:
            raise ValueError("Both validation classes are required.")

        # Cache to reuse fitted model between val and test calls
        if not hasattr(apply_correction, "_response_transport_cache"):
            apply_correction._response_transport_cache = {}
        cache  = apply_correction._response_transport_cache
        digest = hashlib.blake2b(y.tobytes(), digest_size=16).hexdigest()
        key    = (id(results), tuple(alphas), base, float(y_tr_pos_rate), digest)

        if key in cache:
            return cache[key][1 if split == "val" else 2].copy()

        # Collect alpha-response profiles
        Zv, Zt = [], []
        for a in alphas:
            Zv.append(logits(check_probs(results[a]["p_val"])))
            Zt.append(logits(check_probs(results[a]["p_test"])))
        Zv = np.column_stack(Zv)
        Zt = np.column_stack(Zt)
        base_index = alphas.index(base)

        # DistPFN-T anchor
        prior   = np.array([1 - y_tr_pos_rate, y_tr_pos_rate])
        avg     = pt.mean(axis=0)
        tau     = -np.sum(avg * np.log(np.clip(prior, eps, 1)))
        factors = _rt_softmax(avg / tau) / (prior + 1e-8)

        def anchor(a):
            q = a * factors
            return q[:, 1] / q.sum(axis=1)

        qv = anchor(pv)
        qt = anchor(pt)
        ov = np.log(np.clip(qv, eps, 1)) - np.log(np.clip(1 - qv, eps, 1))
        ot = np.log(np.clip(qt, eps, 1)) - np.log(np.clip(1 - qt, eps, 1))

        class ResponseFeatures:
            def scalar(self, Z):
                u = np.clip((Z[:, base_index] - self.mu) / self.sd, -8, 8)
                rbf = np.exp(-0.5 * ((u[:, None] - self.knots) / self.width) ** 2)
                return np.column_stack((np.ones(len(Z)), u, rbf))

            def raw(self, Z):
                B = self.scalar(Z)
                columns = [B[:, 1:]]
                if self.loadings.shape[1]:
                    D = Z[:, self.other] - Z[:, [base_index]]
                    R = (D - B @ self.coef) @ self.loadings
                    columns.extend([R, B[:, [1]] * R, R * np.abs(R)])
                return np.column_stack(columns)

            def fit(self, Z):
                z = Z[:, base_index]
                self.mu = float(z.mean())
                self.sd = max(float(z.std()), 1e-6)
                u = np.clip((z - self.mu) / self.sd, -8, 8)
                self.knots = np.unique(np.quantile(u, [0.1, 0.3, 0.5, 0.7, 0.9]))
                spacing    = np.diff(self.knots)
                self.width = max(float(np.median(spacing)) if len(spacing) else 1.0, 0.35)
                B = self.scalar(Z)
                self.other    = [j for j in range(Z.shape[1]) if j != base_index]
                self.loadings = np.empty((len(self.other), 0))
                if self.other:
                    D = Z[:, self.other] - z[:, None]
                    penalty = np.eye(B.shape[1]) * 1e-3; penalty[0, 0] = 1e-10
                    self.coef = np.linalg.solve(B.T @ B / len(B) + penalty, B.T @ D / len(B))
                    residual  = D - B @ self.coef
                    _, singular, vt = np.linalg.svd(residual, full_matrices=False)
                    cutoff = max(1e-4 * np.sqrt(len(Z)), 0.01 * singular[0])
                    k = min(3, int(np.sum(singular > cutoff)))
                    self.loadings = vt[:k].T
                F = self.raw(Z)
                self.keep   = F.std(axis=0) > 1e-8
                self.scaler = StandardScaler().fit(F[:, self.keep]) if self.keep.any() else None
                return self

            def transform(self, Z):
                if self.scaler is None:
                    return np.empty((len(Z), 0))
                return self.scaler.transform(self.raw(Z)[:, self.keep])

        def transport_weights(source, target, holdout, seed):
            folds = min(3, len(source), len(target))
            if folds < 2:
                return np.ones(len(source)), np.ones(len(holdout))
            F      = np.vstack((source, target))
            domain = np.r_[np.zeros(len(source), dtype=int), np.ones(len(target), dtype=int)]
            cv     = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
            domain_oof      = np.empty(len(F))
            hold_predictions = []
            for tr, va in cv.split(F, domain):
                model = _RTLogisticRegression(C=0.1, class_weight="balanced",
                                              solver="lbfgs", max_iter=1500)
                model.fit(F[tr], domain[tr])
                domain_oof[va] = model.predict_proba(F[va])[:, 1]
                if len(holdout):
                    hold_predictions.append(model.predict_proba(holdout)[:, 1])
            def odds(d):
                d = np.clip(d, 1e-4, 1 - 1e-4)
                return np.clip(d / (1 - d), 0.1, 10.0)
            ws = odds(domain_oof[:len(source)])
            wh = odds(np.mean(hold_predictions, axis=0)) if len(holdout) else np.empty(0)
            return ws / ws.mean(), wh / ws.mean()

        def fit_residual(F, offset, labels, weights, lam):
            X   = np.column_stack((np.ones(len(F)), F))
            reg = np.ones(X.shape[1]); reg[0] = 0.1
            w   = weights / weights.sum()
            def objective(theta):
                eta      = offset + X @ theta
                loss     = np.dot(w, np.logaddexp(0, eta) - labels * eta)
                loss    += 0.5 * lam * np.dot(reg * theta, theta)
                gradient = X.T @ (w * (expit(eta) - labels)) + lam * reg * theta
                return float(loss), gradient
            fitted = _rt_minimize(objective, np.zeros(X.shape[1]), jac=True,
                                  method="L-BFGS-B", options={"maxiter": 2000, "ftol": 1e-11, "gtol": 1e-7})
            if not fitted.success or not np.isfinite(fitted.x).all():
                raise RuntimeError(f"Residual optimizer failed: {fitted.message}")
            return fitted.x

        def predict(F, offset, theta):
            return expit(offset + theta[0] + F @ theta[1:])

        lambdas = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
        mixing  = (0.25, 0.5, 0.75, 1.0)
        nfold   = min(5, int(np.bincount(y, minlength=2).min()))

        selected = None
        gamma    = 0.0
        final_v  = qv.copy()
        final_t  = qt.copy()

        if nfold < 2:
            warnings.warn("Too few minority-class labels; retaining target anchor.")
        else:
            cv  = StratifiedKFold(n_splits=nfold, shuffle=True, random_state=42)
            oof = np.empty((len(lambdas), len(y)))
            oof_weights = np.empty(len(y))

            for fold, (tr, va) in enumerate(cv.split(Zv, y)):
                features = ResponseFeatures().fit(Zv[tr])
                Ftr = features.transform(Zv[tr])
                Fva = features.transform(Zv[va])
                Ft  = features.transform(Zt)
                Dtr = np.column_stack((Zv[tr, base_index], Ftr))
                Dva = np.column_stack((Zv[va, base_index], Fva))
                Dt  = np.column_stack((Zt[:, base_index],  Ft))
                wtr, wva = transport_weights(Dtr, Dt, Dva, seed=42 + fold)
                oof_weights[va] = wva
                for j, lam in enumerate(lambdas):
                    theta      = fit_residual(Ftr, ov[tr], y[tr], wtr, lam)
                    oof[j, va] = predict(Fva, ov[va], theta)

            wn        = oof_weights / oof_weights.sum()
            anchor_ce = float(np.dot(wn, losses(y, qv)))
            best_ce   = anchor_ce

            for j, lam in enumerate(lambdas):
                for g in mixing:
                    q  = (1 - g) * qv + g * oof[j]
                    ce = float(np.dot(wn, losses(y, q)))
                    if ce < best_ce - 1e-8:
                        best_ce  = ce
                        selected = lam
                        gamma    = g

            print(f"[response_transport] alpha={base}, lambda={selected}, mix={gamma:.2f}, "
                  f"weighted_OOF_gain={anchor_ce - best_ce:.10f}, weight_ESS={1 / np.sum(wn**2):.1f}")

            if selected is not None:
                features = ResponseFeatures().fit(Zv)
                Fv = features.transform(Zv)
                Ft = features.transform(Zt)
                Dv = np.column_stack((Zv[:, base_index], Fv))
                Dt = np.column_stack((Zt[:, base_index], Ft))
                weights, _ = transport_weights(Dv, Dt, Dv[:0], seed=42)
                theta   = fit_residual(Fv, ov, y, weights, selected)
                final_v = (1 - gamma) * qv + gamma * predict(Fv, ov, theta)
                final_t = (1 - gamma) * qt + gamma * predict(Ft, ot, theta)

        cache[key] = (results,
                      np.column_stack((1 - final_v, final_v)),
                      np.column_stack((1 - final_t, final_t)))
        return cache[key][1 if split == "val" else 2].copy()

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
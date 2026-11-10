"""
Stage 2 (CPU): Evaluate test-time correction for TableShift datasets.

Methods: tabpfn, distpfn_t, response_transport
Evaluates on both OOD test and IID test.

Usage:
    DATASET=acsincome METHOD=tabpfn            python -m src.evals.eval_tableshift_testcorr
    DATASET=acsincome METHOD=distpfn_t         python -m src.evals.eval_tableshift_testcorr
    DATASET=acsincome METHOD=response_transport python -m src.evals.eval_tableshift_testcorr
"""

import os, pickle
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss, accuracy_score

DATASET   = os.environ.get("DATASET", "acsincome")
METHOD    = os.environ.get("METHOD", "tabpfn")
LOAD_PATH = f"/scratch/jk201/AttPFN/DistPFN-main/probs_tableshift_{DATASET}_2set_testcorr_val.pkl"
OUT_DIR   = "/scratch/jk201/AttPFN/DistPFN-main/results"

os.makedirs(OUT_DIR, exist_ok=True)

# ── Load saved probs ──────────────────────────────────────────────────────────
with open(LOAD_PATH, "rb") as f:
    obj = pickle.load(f)

results         = obj["results"]
best_alpha      = obj["best_alpha"]
y_val           = obj["y_val"]
y_test          = obj["y_test"]
y_iid           = obj["y_iid"]
alpha_grid      = obj["alpha_grid"]
TRAIN_POS_RATE  = obj["train_pos_rate"]

print(f"DATASET={DATASET}  METHOD={METHOD}")
print(f"Best alpha (val ROC): {best_alpha}")
print(f"Train pos rate: {TRAIN_POS_RATE:.3f}")
print(f"OOD val pos rate: {y_val.mean():.3f}")
print(f"OOD test pos rate: {y_test.mean():.3f}")
print(f"IID test pos rate: {y_iid.mean():.3f}\n")

# ── Helper functions ──────────────────────────────────────────────────────────
def cross_entropy(p, q):
    return -np.sum(p * np.log(np.clip(q, 1e-12, 1.0)))

def softmax_temperature(x, T):
    if x.ndim == 1:
        x = x / T; x = x - x.max(); e = np.exp(x); return e / e.sum()
    else:
        x = x / T; x = x - x.max(axis=1, keepdims=True); e = np.exp(x)
        return e / e.sum(axis=1, keepdims=True)

# ── Correction methods ────────────────────────────────────────────────────────
def apply_correction(p, y_tr_pos_rate, method, p_val_for_fit=None, y_val_for_fit=None):
    if method == "tabpfn":
        return p

    if method == "distpfn_t":
        y_prior_train = np.array([1 - y_tr_pos_rate, y_tr_pos_rate])
        P_test_avg = p.mean(axis=0)
        tau        = cross_entropy(P_test_avg, y_prior_train)
        P_test_adj = softmax_temperature(P_test_avg, T=tau)
        adjusted   = (p * P_test_adj) / (y_prior_train + 1e-8)
        return adjusted / adjusted.sum(axis=1, keepdims=True)

    if method == "response_transport":
        import hashlib, warnings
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
        split = identify(p,             [(s, results[base][f"p_{s}"]) for s in ("val", "test", "iid")])

        pv = check_probs(p_val_for_fit)
        pt = check_probs(results[base]["p_test"])
        y  = np.asarray(y_val_for_fit).reshape(-1).astype(np.int64)

        if len(np.unique(y)) != 2:
            raise ValueError("Both validation classes are required.")

        if not hasattr(apply_correction, "_rt_cache"):
            apply_correction._rt_cache = {}
        cache  = apply_correction._rt_cache
        digest = hashlib.blake2b(y.tobytes(), digest_size=16).hexdigest()
        key    = (id(results), tuple(alphas), base, float(y_tr_pos_rate), digest)

        if key in cache:
            idx = {"val": 1, "test": 2, "iid": 3}[split]
            return cache[key][idx].copy()

        # Collect alpha-response profiles
        Zv, Zt, Zi = [], [], []
        for a in alphas:
            Zv.append(logits(check_probs(results[a]["p_val"])))
            Zt.append(logits(check_probs(results[a]["p_test"])))
            Zi.append(logits(check_probs(results[a]["p_iid"])))
        Zv = np.column_stack(Zv)
        Zt = np.column_stack(Zt)
        Zi = np.column_stack(Zi)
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
        qi = anchor(check_probs(results[base]["p_iid"]))
        ov = np.log(np.clip(qv, eps, 1)) - np.log(np.clip(1 - qv, eps, 1))
        ot = np.log(np.clip(qt, eps, 1)) - np.log(np.clip(1 - qt, eps, 1))
        oi = np.log(np.clip(qi, eps, 1)) - np.log(np.clip(1 - qi, eps, 1))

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
            domain_oof       = np.empty(len(F))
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
        final_i  = qi.copy()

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

            print(f"[response_transport] lambda={selected}, mix={gamma:.2f}, "
                  f"OOF_gain={anchor_ce - best_ce:.6f}")

            if selected is not None:
                features = ResponseFeatures().fit(Zv)
                Fv = features.transform(Zv)
                Ft = features.transform(Zt)
                Fi = features.transform(Zi)
                Dv = np.column_stack((Zv[:, base_index], Fv))
                Dt = np.column_stack((Zt[:, base_index], Ft))
                weights, _ = transport_weights(Dv, Dt, Dv[:0], seed=42)
                theta   = fit_residual(Fv, ov, y, weights, selected)
                final_v = (1 - gamma) * qv + gamma * predict(Fv, ov, theta)
                final_t = (1 - gamma) * qt + gamma * predict(Ft, ot, theta)
                final_i = (1 - gamma) * qi + gamma * predict(Fi, oi, theta)

        cache[key] = (results,
                      np.column_stack((1 - final_v, final_v)),
                      np.column_stack((1 - final_t, final_t)),
                      np.column_stack((1 - final_i, final_i)))
        idx = {"val": 1, "test": 2, "iid": 3}[split]
        return cache[key][idx].copy()

    raise ValueError(f"Unknown method: {method}")

# ── Evaluate ──────────────────────────────────────────────────────────────────
p_val_base  = results[best_alpha]["p_val"]
p_test_base = results[best_alpha]["p_test"]
p_iid_base  = results[best_alpha]["p_iid"]

p_val_corr  = apply_correction(p_val_base,  TRAIN_POS_RATE, METHOD,
                               p_val_for_fit=p_val_base, y_val_for_fit=y_val)
p_test_corr = apply_correction(p_test_base, TRAIN_POS_RATE, METHOD,
                               p_val_for_fit=p_val_base, y_val_for_fit=y_val)
p_iid_corr  = apply_correction(p_iid_base,  TRAIN_POS_RATE, METHOD,
                               p_val_for_fit=p_val_base, y_val_for_fit=y_val)

# ── Optimal threshold on val ──────────────────────────────────────────────────
thresholds  = np.arange(0.30, 0.70, 0.001)
best_thresh = max(thresholds, key=lambda t: accuracy_score(y_val, p_val_corr[:, 1] >= t))

val_roc  = roc_auc_score(y_val,  p_val_corr[:, 1])
val_ce   = log_loss(y_val,  p_val_corr)
val_acc  = accuracy_score(y_val,  p_val_corr[:, 1] >= best_thresh)

ood_roc  = roc_auc_score(y_test, p_test_corr[:, 1])
ood_ce   = log_loss(y_test, p_test_corr)
ood_acc  = accuracy_score(y_test, p_test_corr[:, 1] >= best_thresh)

iid_roc  = roc_auc_score(y_iid,  p_iid_corr[:, 1])
iid_ce   = log_loss(y_iid,  p_iid_corr)
iid_acc  = accuracy_score(y_iid,  p_iid_corr[:, 1] >= best_thresh)

print(f"\n=== {DATASET} | METHOD={METHOD} | alpha={best_alpha} | thresh={best_thresh:.3f} ===")
print(f"Val  ROC={val_roc:.4f}  CE={val_ce:.4f}  ACC={val_acc:.4f}")
print(f"OOD  ROC={ood_roc:.4f}  CE={ood_ce:.4f}  ACC={ood_acc:.4f}")
print(f"IID  ROC={iid_roc:.4f}  CE={iid_ce:.4f}  ACC={iid_acc:.4f}")

# ── Save CSV ──────────────────────────────────────────────────────────────────
row = {
    "dataset":          DATASET,
    "method":           METHOD,
    "best_alpha":       best_alpha,
    "best_thresh":      round(best_thresh, 3),
    "train_pos_rate":   round(TRAIN_POS_RATE, 4),
    "ood_val_pos_rate": round(float(y_val.mean()), 4),
    "ood_test_pos_rate":round(float(y_test.mean()), 4),
    "iid_test_pos_rate":round(float(y_iid.mean()), 4),
    "val_roc":  round(val_roc, 4),
    "val_ce":   round(val_ce,  4),
    "val_acc":  round(val_acc, 4),
    "ood_roc":  round(ood_roc, 4),
    "ood_ce":   round(ood_ce,  4),
    "ood_acc":  round(ood_acc, 4),
    "iid_roc":  round(iid_roc, 4),
    "iid_ce":   round(iid_ce,  4),
    "iid_acc":  round(iid_acc, 4),
}

out_path = os.path.join(OUT_DIR, f"tableshift_{DATASET}_{METHOD}.csv")
pd.DataFrame([row]).to_csv(out_path, index=False)
print(f"\nSaved: {out_path}")

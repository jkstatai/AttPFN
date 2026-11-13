"""
Stage 2 (CPU): RT Feature Boost for TableShift.

Applies response_transport then adds XGBoost residual boosting on top.
q_new = sigmoid(logit(q_RT) + gamma * h(X, features))
gamma=0 fallback returns pure response_transport.

Methods: tabpfn, distpfn_t, response_transport, rt_boost

Usage:
    DATASET=diabetes_readmission METHOD=tabpfn             python -m src.evals.eval_tableshift_boost
    DATASET=diabetes_readmission METHOD=distpfn_t          python -m src.evals.eval_tableshift_boost
    DATASET=diabetes_readmission METHOD=response_transport python -m src.evals.eval_tableshift_boost
    DATASET=diabetes_readmission METHOD=rt_boost           python -m src.evals.eval_tableshift_boost
    DATASET=college_scorecard    METHOD=rt_boost           python -m src.evals.eval_tableshift_boost

Reads:  probs_tableshift_{DATASET}_boost_val.pkl
Saves:  results/tableshift_{DATASET}_boost_{METHOD}.csv
"""
import os, pickle, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score, log_loss, accuracy_score

warnings.filterwarnings("ignore")

DATASET   = os.environ.get("DATASET", "diabetes_readmission")
METHOD    = os.environ.get("METHOD", "rt_boost")
ROOT      = Path("/scratch/jk201/AttPFN/DistPFN-main")
LOAD_PATH = ROOT / f"probs_tableshift_{DATASET}_boost_val.pkl"
OUT_DIR   = ROOT / "results"
SCHEMA    = "rt_feature_cache_v1"

os.makedirs(OUT_DIR, exist_ok=True)

with LOAD_PATH.open("rb") as f:
    obj = pickle.load(f)

if obj.get("schema") != SCHEMA:
    raise ValueError("Run eval_save_probs_tableshift_boost.py first.")

results        = obj["results"]
best_alpha     = obj["best_alpha"]
y_val          = obj["y_val"]
y_test         = obj["y_test"]
y_iid          = obj.get("y_iid")
alpha_grid     = obj["alpha_grid"]
TRAIN_POS_RATE = obj["train_pos_rate"]
X_val          = obj["X_val"]
X_test         = obj["X_test"]
X_train        = obj["X_train"]
y_train        = obj["y_train"]

print(f"DATASET={DATASET}  METHOD={METHOD}")
print(f"Best alpha: {best_alpha}, train_pos_rate: {TRAIN_POS_RATE:.3f}")
print(f"OOD val: n={len(y_val)}, pos={y_val.mean():.3f}")
print(f"OOD test: n={len(y_test)}, pos={y_test.mean():.3f}\n")

# ── Helpers ────────────────────────────────────────────────────────────────────
EPS = 1e-12

def cross_entropy(p, q):
    return -np.sum(p * np.log(np.clip(q, EPS, 1.0)))

def softmax_temperature(x, T):
    if x.ndim == 1:
        x = x / T; x -= x.max(); e = np.exp(x); return e / e.sum()
    x = x / T; x -= x.max(axis=1, keepdims=True); e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)

def check_probs(a):
    a = np.asarray(a, dtype=float)
    if a.ndim != 2 or a.shape[1] != 2 or len(a) == 0:
        raise ValueError("Probabilities must have shape (n, 2).")
    return a

def identify(a, candidates):
    matches = [key for key, value in candidates if a is value]
    if len(matches) == 1:
        return matches[0]
    matches = [key for key, value in candidates
               if np.shape(a) == np.shape(value) and np.array_equal(a, value)]
    if len(matches) != 1:
        raise ValueError("Cannot identify array uniquely.")
    return matches[0]

# ── Core correction methods ────────────────────────────────────────────────────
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

    if method in ("response_transport", "rt_boost"):
        import hashlib
        from scipy.optimize import minimize as _rt_minimize
        from scipy.special import expit, softmax as _rt_softmax
        from sklearn.linear_model import LogisticRegression as _RTLogisticRegression
        from sklearn.model_selection import StratifiedKFold
        from sklearn.preprocessing import StandardScaler

        eps = 1e-12

        if p_val_for_fit is None or y_val_for_fit is None:
            raise ValueError("response_transport requires validation data.")

        alphas = sorted(list(alpha_grid), key=float)
        base   = identify(p_val_for_fit, [(a, results[a]["p_val"]) for a in alphas])
        split  = identify(p, [(s, results[base][f"p_{s}"]) for s in ("val", "test", "iid")])

        pv = check_probs(p_val_for_fit)
        pt = check_probs(results[base]["p_test"])
        y  = np.asarray(y_val_for_fit).reshape(-1).astype(np.int64)

        if not hasattr(apply_correction, "_rt_cache"):
            apply_correction._rt_cache = {}
        cache  = apply_correction._rt_cache
        digest = hashlib.blake2b(y.tobytes(), digest_size=16).hexdigest()
        key    = (id(results), tuple(alphas), base, float(y_tr_pos_rate), digest)

        if key in cache:
            idx = {"val": 1, "test": 2, "iid": 3}[split]
            return cache[key][idx].copy()

        def logits(a):
            return np.log(np.clip(a[:, 1], eps, 1)) - np.log(np.clip(a[:, 0], eps, 1))

        def losses(y, q):
            q = np.clip(q, eps, 1 - eps)
            return -y * np.log(q) - (1 - y) * np.log1p(-q)

        Zv, Zt, Zi = [], [], []
        for a in alphas:
            Zv.append(logits(check_probs(results[a]["p_val"])))
            Zt.append(logits(check_probs(results[a]["p_test"])))
            Zi.append(logits(check_probs(results[a]["p_iid"])))
        Zv = np.column_stack(Zv)
        Zt = np.column_stack(Zt)
        Zi = np.column_stack(Zi)
        base_index = alphas.index(base)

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
            domain = np.r_[np.zeros(len(source), int), np.ones(len(target), int)]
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
            from scipy.special import expit as _expit
            def objective(theta):
                eta      = offset + X @ theta
                loss     = np.dot(w, np.logaddexp(0, eta) - labels * eta)
                loss    += 0.5 * lam * np.dot(reg * theta, theta)
                gradient = X.T @ (w * (_expit(eta) - labels)) + lam * reg * theta
                return float(loss), gradient
            fitted = _rt_minimize(objective, np.zeros(X.shape[1]), jac=True,
                                  method="L-BFGS-B", options={"maxiter": 2000, "ftol": 1e-11, "gtol": 1e-7})
            if not fitted.success or not np.isfinite(fitted.x).all():
                raise RuntimeError(f"Residual optimizer failed: {fitted.message}")
            return fitted.x

        def predict(F, offset, theta):
            from scipy.special import expit as _expit
            return _expit(offset + theta[0] + F @ theta[1:])

        lambdas = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
        mixing  = (0.25, 0.5, 0.75, 1.0)
        nfold   = min(5, int(np.bincount(y, minlength=2).min()))

        selected = None; gamma = 0.0
        final_v  = qv.copy(); final_t = qt.copy(); final_i = qi.copy()

        if nfold >= 2:
            cv  = StratifiedKFold(n_splits=nfold, shuffle=True, random_state=42)
            oof = np.empty((len(lambdas), len(y)))
            oof_weights = np.empty(len(y))
            for fold, (tr, va) in enumerate(cv.split(Zv, y)):
                features = ResponseFeatures().fit(Zv[tr])
                Ftr = features.transform(Zv[tr]); Fva = features.transform(Zv[va])
                Ft  = features.transform(Zt)
                Dtr = np.column_stack((Zv[tr, base_index], Ftr))
                Dva = np.column_stack((Zv[va, base_index], Fva))
                Dt  = np.column_stack((Zt[:, base_index], Ft))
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
                        best_ce = ce; selected = lam; gamma = g
            print(f"[response_transport] lambda={selected}, mix={gamma:.2f}, OOF_gain={anchor_ce-best_ce:.6f}")
            if selected is not None:
                features = ResponseFeatures().fit(Zv)
                Fv = features.transform(Zv); Ft = features.transform(Zt); Fi = features.transform(Zi)
                Dv = np.column_stack((Zv[:, base_index], Fv))
                Dt = np.column_stack((Zt[:, base_index], Ft))
                weights, _ = transport_weights(Dv, Dt, Dv[:0], seed=42)
                theta   = fit_residual(Fv, ov, y, weights, selected)
                final_v = (1 - gamma) * qv + gamma * predict(Fv, ov, theta)
                final_t = (1 - gamma) * qt + gamma * predict(Ft, ot, theta)
                final_i = (1 - gamma) * qi + gamma * predict(Fi, oi, theta)

        rt_v = np.column_stack((1 - final_v, final_v))
        rt_t = np.column_stack((1 - final_t, final_t))
        rt_i = np.column_stack((1 - final_i, final_i))

        cache[key] = (results, rt_v, rt_t, rt_i)

        if method == "response_transport":
            idx = {"val": 1, "test": 2, "iid": 3}[split]
            return cache[key][idx].copy()

        # ── RT Boost: XGBoost on top of RT ────────────────────────────────────
        if method == "rt_boost":
            try:
                import xgboost as xgb
            except ImportError:
                raise ImportError("xgboost not installed. Run: pip install xgboost")
            from scipy.special import expit as _expit, logit as _logit
            from sklearn.model_selection import StratifiedKFold

            # RT logit offsets
            ov_rt = _logit(np.clip(final_v, EPS, 1 - EPS))
            ot_rt = _logit(np.clip(final_t, EPS, 1 - EPS))

            DEPTHS      = [2, 3]
            ROUNDS      = [40, 120, 240]
            SHRINKAGES  = [0.25, 0.5, 1.0]
            GAMMAS      = [0.0, 0.25, 0.5, 0.75, 1.0]
            INNER_FOLDS = 3
            OUTER_FOLDS = int(os.environ.get("OUTER_FOLDS", "3"))
            SEED        = 42

            n_val = len(y)
            if n_val < 20:
                print("[rt_boost] Too few val samples, falling back to response_transport")
                idx = {"val": 1, "test": 2, "iid": 3}[split]
                return cache[key][idx].copy()

            def boost_predict(model, X, offset, gamma):
                dmat = xgb.DMatrix(X, base_margin=offset)
                h = model.predict(dmat)
                return _expit(offset + gamma * h)

            def select_boost(X_tr, y_tr, ov_tr, X_va, y_va, ov_va):
                """Inner CV to select depth/rounds/shrinkage/gamma."""
                best_acc = -np.inf; best_cfg = None; best_model = None
                inner_cv = StratifiedKFold(min(INNER_FOLDS, int(np.bincount(y_tr).min())),
                                           shuffle=True, random_state=SEED)
                for depth in DEPTHS:
                    for rounds in ROUNDS:
                        for shrink in SHRINKAGES:
                            # Cross-fit h on training data
                            h_oof = np.zeros(len(y_tr))
                            for itr, iva in inner_cv.split(X_tr, y_tr):
                                dm = xgb.DMatrix(X_tr[itr], label=y_tr[itr],
                                                 base_margin=ov_tr[itr])
                                m = xgb.train({"max_depth": depth, "eta": shrink,
                                               "objective": "binary:logistic",
                                               "eval_metric": "logloss",
                                               "nthread": 2, "seed": SEED},
                                              dm, num_boost_round=rounds, verbose_eval=False)
                                dv = xgb.DMatrix(X_tr[iva], base_margin=ov_tr[iva])
                                h_oof[iva] = m.predict(dv)
                            # Select gamma on inner val
                            for gamma in GAMMAS:
                                q = _expit(ov_tr + gamma * h_oof)
                                acc = accuracy_score(y_tr, q >= 0.5)
                                if acc > best_acc:
                                    best_acc = acc; best_cfg = (depth, rounds, shrink, gamma)
                # Refit on full tr with best config
                if best_cfg is None:
                    return None, 0.0
                depth, rounds, shrink, gamma = best_cfg
                dm = xgb.DMatrix(X_tr, label=y_tr, base_margin=ov_tr)
                model = xgb.train({"max_depth": depth, "eta": shrink,
                                   "objective": "binary:logistic",
                                   "eval_metric": "logloss",
                                   "nthread": 2, "seed": SEED},
                                  dm, num_boost_round=rounds, verbose_eval=False)
                return model, gamma

            # Outer CV for unbiased val estimate
            outer_cv = StratifiedKFold(min(OUTER_FOLDS, int(np.bincount(y).min())),
                                       shuffle=True, random_state=SEED)
            oof_boost = final_v.copy()
            for tr, va in outer_cv.split(X_val, y):
                model, gamma = select_boost(X_val[tr], y[tr], ov_rt[tr],
                                            X_val[va], y[va], ov_rt[va])
                if model is None or gamma == 0.0:
                    continue
                oof_boost[va] = boost_predict(model, X_val[va], ov_rt[va], gamma)

            # Final refit on all val
            final_model, final_gamma = select_boost(X_val, y, ov_rt,
                                                    X_val, y, ov_rt)
            print(f"[rt_boost] final_gamma={final_gamma}")

            if final_model is None or final_gamma == 0.0:
                print("[rt_boost] No improvement found, using response_transport")
                idx = {"val": 1, "test": 2, "iid": 3}[split]
                return cache[key][idx].copy()

            boost_v = boost_predict(final_model, X_val,  ov_rt, final_gamma)
            boost_t = boost_predict(final_model, X_test, ot_rt, final_gamma)

            boost_v2 = np.column_stack((1 - boost_v, boost_v))
            boost_t2 = np.column_stack((1 - boost_t, boost_t))

            # Store iid same as RT
            if split == "val":   return boost_v2
            if split == "test":  return boost_t2
            return rt_i

    raise ValueError(f"Unknown method: {method}")


# ── Evaluate ───────────────────────────────────────────────────────────────────
p_val_base  = results[best_alpha]["p_val"]
p_test_base = results[best_alpha]["p_test"]
p_iid_base  = results[best_alpha].get("p_iid", p_test_base)

p_val_corr  = apply_correction(p_val_base,  TRAIN_POS_RATE, METHOD,
                               p_val_for_fit=p_val_base, y_val_for_fit=y_val)
p_test_corr = apply_correction(p_test_base, TRAIN_POS_RATE, METHOD,
                               p_val_for_fit=p_val_base, y_val_for_fit=y_val)
p_iid_corr  = apply_correction(p_iid_base,  TRAIN_POS_RATE, METHOD,
                               p_val_for_fit=p_val_base, y_val_for_fit=y_val)

thresholds  = np.arange(0.30, 0.70, 0.001)
best_thresh = max(thresholds, key=lambda t: accuracy_score(y_val, p_val_corr[:, 1] >= t))

val_roc = roc_auc_score(y_val,  p_val_corr[:, 1])
val_ce  = log_loss(y_val,  p_val_corr)
val_acc = accuracy_score(y_val,  p_val_corr[:, 1] >= best_thresh)

ood_roc = roc_auc_score(y_test, p_test_corr[:, 1])
ood_ce  = log_loss(y_test, p_test_corr)
ood_acc = accuracy_score(y_test, p_test_corr[:, 1] >= best_thresh)

iid_roc = iid_ce = iid_acc = None
if y_iid is not None:
    iid_roc = roc_auc_score(y_iid, p_iid_corr[:, 1])
    iid_ce  = log_loss(y_iid, p_iid_corr)
    iid_acc = accuracy_score(y_iid, p_iid_corr[:, 1] >= best_thresh)

print(f"\n=== {DATASET} | METHOD={METHOD} | alpha={best_alpha} | thresh={best_thresh:.3f} ===")
print(f"Val  ROC={val_roc:.4f}  CE={val_ce:.4f}  ACC={val_acc:.4f}")
print(f"OOD  ROC={ood_roc:.4f}  CE={ood_ce:.4f}  ACC={ood_acc:.4f}")
if iid_roc:
    print(f"IID  ROC={iid_roc:.4f}  CE={iid_ce:.4f}  ACC={iid_acc:.4f}")

row = {
    "dataset":           DATASET,
    "method":            f"boost_{METHOD}",
    "best_alpha":        best_alpha,
    "best_thresh":       round(best_thresh, 3),
    "train_pos_rate":    round(TRAIN_POS_RATE, 4),
    "ood_val_pos_rate":  round(float(y_val.mean()), 4),
    "ood_test_pos_rate": round(float(y_test.mean()), 4),
    "iid_test_pos_rate": round(float(y_iid.mean()), 4) if y_iid is not None else None,
    "val_roc":  round(val_roc, 4), "val_ce":  round(val_ce,  4), "val_acc":  round(val_acc, 4),
    "ood_roc":  round(ood_roc, 4), "ood_ce":  round(ood_ce,  4), "ood_acc":  round(ood_acc, 4),
    "iid_roc":  round(iid_roc, 4) if iid_roc else None,
    "iid_ce":   round(iid_ce,  4) if iid_ce  else None,
    "iid_acc":  round(iid_acc, 4) if iid_acc else None,
}

out_path = OUT_DIR / f"tableshift_{DATASET}_boost_{METHOD}.csv"
pd.DataFrame([row]).to_csv(out_path, index=False)
print(f"\nSaved: {out_path}")

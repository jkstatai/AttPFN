"""
Stage 2 (CPU): Evaluate joint shift correction for TableShift.

Loads the pkl from eval_save_probs_tableshift_joint.py and applies
tabpfn / distpfn_t / response_transport / joint_shift.

Usage:
    DATASET=diabetes_readmission METHOD=tabpfn             python -m src.evals.eval_tableshift_joint
    DATASET=diabetes_readmission METHOD=distpfn_t          python -m src.evals.eval_tableshift_joint
    DATASET=diabetes_readmission METHOD=response_transport python -m src.evals.eval_tableshift_joint
    DATASET=diabetes_readmission METHOD=joint_shift        python -m src.evals.eval_tableshift_joint
    DATASET=college_scorecard    METHOD=joint_shift        python -m src.evals.eval_tableshift_joint
"""

import os, pickle
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss, accuracy_score

DATASET   = os.environ.get("DATASET", "diabetes_readmission")
METHOD    = os.environ.get("METHOD", "tabpfn")
LOAD_PATH = f"/scratch/jk201/AttPFN/DistPFN-main/probs_tableshift_{DATASET}_joint_val.pkl"
OUT_DIR   = "/scratch/jk201/AttPFN/DistPFN-main/results"

os.makedirs(OUT_DIR, exist_ok=True)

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
print(f"Best alpha (calib ROC): {best_alpha}")
print(f"Train pos rate: {TRAIN_POS_RATE:.3f}")
print(f"OOD calib pos rate: {y_val.mean():.3f}")
print(f"OOD test pos rate:  {y_test.mean():.3f}")
print(f"IID test pos rate:  {y_iid.mean():.3f}\n")

# ── Helper ────────────────────────────────────────────────────────────────────
def cross_entropy(p, q):
    return -np.sum(p * np.log(np.clip(q, 1e-12, 1.0)))

def softmax_temperature(x, T):
    if x.ndim == 1:
        x = x / T; x -= x.max(); e = np.exp(x); return e / e.sum()
    x = x / T; x -= x.max(axis=1, keepdims=True); e = np.exp(x)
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
                raise ValueError("Pass the original results[alpha]['p_val'] or ['p_test'] array.")
            return matches[0]

        def logits(a):
            return np.log(np.clip(a[:, 1], eps, 1)) - np.log(np.clip(a[:, 0], eps, 1))

        def losses(y, q):
            q = np.clip(q, eps, 1 - eps)
            return -y * np.log(q) - (1 - y) * np.log1p(-q)

        if p_val_for_fit is None or y_val_for_fit is None:
            raise ValueError("response_transport requires validation data.")

        alphas = sorted(list(alpha_grid), key=float)
        base   = identify(p_val_for_fit, [(a, results[a]["p_val"]) for a in alphas])
        split  = identify(p, [(s, results[base][f"p_{s}"]) for s in ("val", "test", "iid")])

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

    if method == "joint_shift":
        import copy, time, torch
        from torch import nn
        from torch.nn import functional as F
        from scipy.special import expit, logit, softmax as _softmax
        from sklearn.model_selection import StratifiedKFold, train_test_split
        from sklearn.linear_model import LogisticRegression as _LR

        EPS2 = 1e-7
        RANK = int(os.environ.get("RANK", "8"))
        STEPS = int(os.environ.get("STEPS", "900"))
        FOLDS = int(os.environ.get("FOLDS", "3"))
        LR = float(os.environ.get("LEARNING_RATE", "0.01"))
        DOMAIN_W = float(os.environ.get("DOMAIN_WEIGHT", "0.25"))
        RANK_W = float(os.environ.get("RANK_WEIGHT", "0.2"))
        RIDGE = float(os.environ.get("RIDGE", "0.001"))
        SOURCE_CAP = int(os.environ.get("SOURCE_CAP", "20000"))
        SEED = int(os.environ.get("SEED", "42"))
        DEVICE = os.environ.get("ADAPT_DEVICE", "cpu")

        # Load features from pkl
        obj2 = None
        import pickle as _pkl
        with open(LOAD_PATH, "rb") as _f:
            obj2 = _pkl.load(_f)
        if "X_val" not in obj2 or "X_test" not in obj2 or "X_source" not in obj2:
            raise ValueError("joint_shift requires X_val/X_test/X_source in pkl. Use eval_save_probs_tableshift_joint.py")

        Xs = np.asarray(obj2["X_source"], dtype=np.float32)
        ys = np.asarray(obj2["y_source"], dtype=int)
        X_target = np.asarray(obj2["X_val"],  dtype=np.float32)
        X_test_f = np.asarray(obj2["X_test"], dtype=np.float32)
        names = list(map(str, obj2["feat_cols"]))

        pv_base = check_probs(p_val_for_fit)
        pt_base = check_probs(results[best_alpha]["p_test"])
        y = np.asarray(y_val_for_fit).reshape(-1).astype(np.int64)

        def _logits2(a):
            return logit(np.clip(a[:, 1], EPS2, 1-EPS2))

        zv = _logits2(pv_base)
        zt = _logits2(pt_base)

        def _platt(z, y):
            lr = _LR(C=1., solver="lbfgs", max_iter=1000)
            lr.fit(z.reshape(-1,1), y)
            return float(lr.coef_[0,0]), float(lr.intercept_[0])

        class _FM:
            def fit(self, X, names):
                X = np.asarray(X, dtype=np.float32)
                self.keep = np.flatnonzero(np.std(X, 0) > 1e-8)
                Z = X[:, self.keep]
                self.mu = Z.mean(0); self.sd = np.maximum(Z.std(0), .25)
                self.hinges = []
                for j in range(Z.shape[1]):
                    if len(np.unique(Z[:min(len(Z),3000),j])) > 8:
                        u = (Z[:,j]-self.mu[j])/self.sd[j]
                        for k in np.unique(np.quantile(u,[.33,.67])):
                            self.hinges.append((j,float(k)))
                raw = self._raw(X)
                self.om = raw.mean(0); self.osd = np.maximum(raw.std(0),.5)
                bid = list(range(len(self.keep)+len(self.hinges)))
                self.block_ids = np.array(bid)
                return self
            def _raw(self, X):
                z = np.clip((np.asarray(X,dtype=np.float32)[:,self.keep]-self.mu)/self.sd,-5,5)
                if self.hinges:
                    z = np.column_stack([z]+[np.maximum(z[:,j]-k,0) for j,k in self.hinges])
                return z.astype(np.float32)
            def transform(self, X):
                return ((self._raw(X)-self.om)/self.osd).astype(np.float32)

        class _RS(nn.Module):
            def __init__(self, d, block_ids, rank, a=1., b=0.):
                super().__init__()
                self.U = nn.Parameter(torch.randn(d,rank)*.08)
                self.head = nn.Parameter(torch.randn(rank,2)*.03)
                self.lin = nn.Linear(d,2); nn.init.zeros_(self.lin.weight); nn.init.zeros_(self.lin.bias)
                self.log_a = nn.Parameter(torch.tensor(float(np.log(max(a,1e-3)))))
                self.b_p = nn.Parameter(torch.tensor(float(b)))
                self.mblocks = []
                for g in np.unique(block_ids):
                    ix = np.flatnonzero(block_ids==g)
                    if len(ix)>1:
                        nm = f'bl_{len(self.mblocks)}'
                        self.register_buffer(nm, torch.tensor(ix,dtype=torch.long))
                        self.mblocks.append(nm)
            def factors(self, x):
                v = (x@self.U).square() - x.square()@self.U.square()
                for nm in self.mblocks:
                    ix=getattr(self,nm); xx=x[:,ix]; u=self.U[ix]
                    v = v - ((xx@u).square()-xx.square()@u.square())
                return .5*v
            def components(self, x):
                v = self.lin(x)+self.factors(x)@self.head
                return v[:,0], v[:,1]
            def target(self, x, z):
                _,h = self.components(x)
                return torch.exp(torch.clamp(self.log_a,-4,3))*z+self.b_p+h
            def ridge(self):
                return self.U.square().sum()+self.head.square().sum()+self.lin.weight.square().sum()

        def _fit(Xs, ys, X, y, z, enc, seed, fixed=None):
            torch.manual_seed(seed); rng = np.random.default_rng(seed)
            if len(ys)>SOURCE_CAP:
                idx,_ = train_test_split(np.arange(len(ys)),train_size=SOURCE_CAP,random_state=seed,stratify=ys)
                Xs,ys = Xs[idx],ys[idx]
            if fixed is None:
                tr,va = train_test_split(np.arange(len(y)),test_size=.2,random_state=seed,stratify=y)
            else:
                tr=np.arange(len(y)); va=np.array([],dtype=int)
            S=torch.as_tensor(enc.transform(Xs),device=DEVICE)
            T=torch.as_tensor(enc.transform(X[tr]),device=DEVICE)
            yt=torch.as_tensor(y[tr],dtype=torch.float32,device=DEVICE)
            zt=torch.as_tensor(z[tr],dtype=torch.float32,device=DEVICE)
            if len(va):
                V=torch.as_tensor(enc.transform(X[va]),device=DEVICE)
                zv2=torch.as_tensor(z[va],dtype=torch.float32,device=DEVICE)
            a2,b2=_platt(z[tr],y[tr])
            model=_RS(S.shape[1],enc.block_ids,RANK,a2,b2).to(DEVICE)
            opt=torch.optim.Adam(model.parameters(),lr=LR)
            si=[np.flatnonzero(ys==c) for c in [0,1]]
            ti=[np.flatnonzero(y[tr]==c) for c in [0,1]]
            best=np.inf; bstate=None; bad=0; bstep=0
            ms=fixed if fixed is not None else STEPS
            for step in range(1,ms+1):
                model.train(); opt.zero_grad()
                bs=min(128,len(si[0]),len(si[1]),len(ti[0]),len(ti[1]))
                sid=np.r_[rng.choice(si[0],bs),rng.choice(si[1],bs)]
                tid=np.r_[rng.choice(ti[0],bs),rng.choice(ti[1],bs)]
                xd=torch.cat([S[sid],T[tid]],0)
                yd=torch.tensor(np.tile(np.r_[np.zeros(bs),np.ones(bs)],2),dtype=torch.float32,device=DEVICE)
                dd=torch.cat([torch.zeros(2*bs,device=DEVICE),torch.ones(2*bs,device=DEVICE)])
                s2,h=model.components(xd)
                dl=F.binary_cross_entropy_with_logits(s2+(2*yd-1)*h/2,dd)
                ii=rng.integers(0,len(tr),size=min(512,len(tr)))
                eta=model.target(T[ii],zt[ii])
                ce=F.binary_cross_entropy_with_logits(eta,yt[ii])
                pos=rng.choice(ti[1],min(bs*2,len(ti[1]))); neg=rng.choice(ti[0],min(bs*2,len(ti[0])))
                rk=F.softplus(-(model.target(T[pos],zt[pos])-model.target(T[neg],zt[neg]))).mean()
                loss=ce+DOMAIN_W*dl+RANK_W*rk+RIDGE*model.ridge()
                if not torch.isfinite(loss): break
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.); opt.step()
                if len(va) and (step%40==0 or step==ms):
                    model.eval()
                    with torch.no_grad(): q=torch.sigmoid(model.target(V,zv2)).cpu().numpy()
                    val=float(log_loss(y[va],np.clip(q,EPS2,1-EPS2),labels=[0,1]))
                    if val<best-1e-5: best=val; bstate=copy.deepcopy(model.state_dict()); bstep=step; bad=0
                    else: bad+=1
                    if bad>=6 and step>=160: break
            if bstate: model.load_state_dict(bstate)
            return model, bstep or ms

        def _pred(model, enc, X, z):
            model.eval()
            with torch.no_grad():
                x=torch.as_tensor(enc.transform(X),device=DEVICE)
                zz=torch.as_tensor(z,dtype=torch.float32,device=DEVICE)
                return torch.sigmoid(model.target(x,zz)).cpu().numpy()

        torch.set_num_threads(int(os.environ.get("CPU_THREADS","2")))
        nfold = min(FOLDS, int(np.bincount(y, minlength=2).min()))
        if nfold < 2:
            # fallback to distpfn_t
            return apply_correction(p, y_tr_pos_rate, "distpfn_t")

        enc = _FM().fit(np.vstack((Xs, X_target)), names)
        cv = StratifiedKFold(nfold, shuffle=True, random_state=SEED)
        oof = np.empty(len(y)); oof_platt = np.empty(len(y))
        for f,(tr,va) in enumerate(cv.split(X_target,y)):
            a2,b2=_platt(zv[tr],y[tr]); oof_platt[va]=a2*zv[va]+b2
            m,_ = _fit(Xs,ys,X_target[tr],y[tr],zv[tr],enc,SEED+f)
            oof[va] = _pred(m,enc,X_target[va],zv[va])

        steps = max(40, STEPS)
        final, _ = _fit(Xs,ys,X_target,y,zv,enc,SEED+100,fixed=steps)
        a2,b2 = _platt(zv,y)
        platt_t = a2*zt+b2

        # Select best gamma by val CE
        best_ce2=np.inf; best_g=1.0
        for g in [.25,.5,.75,1.]:
            q=(1-g)*expit(oof_platt)+g*oof
            ce2=float(log_loss(y,np.clip(q,EPS2,1-EPS2),labels=[0,1]))
            if ce2<best_ce2: best_ce2=ce2; best_g=g

        # Apply to val/test/iid
        split = identify(p, [(s, results[best_alpha][f"p_{s}"]) for s in ("val","test","iid")])
        if split == "val":
            q_final = (1-best_g)*expit(oof_platt)+best_g*oof
        elif split == "test":
            q_final = (1-best_g)*expit(platt_t)+best_g*_pred(final,enc,X_test_f,zt)
        else:
            q_final = expit(a2*_logits2(results[best_alpha]["p_iid"])+b2)
        print(f"[joint_shift] gamma={best_g}, val_CE={best_ce2:.4f}")
        return np.column_stack((1-q_final, q_final))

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

thresholds  = np.arange(0.30, 0.70, 0.001)
best_thresh = max(thresholds, key=lambda t: accuracy_score(y_val, p_val_corr[:, 1] >= t))

val_roc = roc_auc_score(y_val,  p_val_corr[:, 1])
val_ce  = log_loss(y_val,  p_val_corr)
val_acc = accuracy_score(y_val,  p_val_corr[:, 1] >= best_thresh)

ood_roc = roc_auc_score(y_test, p_test_corr[:, 1])
ood_ce  = log_loss(y_test, p_test_corr)
ood_acc = accuracy_score(y_test, p_test_corr[:, 1] >= best_thresh)

iid_roc = roc_auc_score(y_iid,  p_iid_corr[:, 1])
iid_ce  = log_loss(y_iid,  p_iid_corr)
iid_acc = accuracy_score(y_iid,  p_iid_corr[:, 1] >= best_thresh)

print(f"\n=== {DATASET} | METHOD={METHOD} (structured) | alpha={best_alpha} | thresh={best_thresh:.3f} ===")
print(f"Val  ROC={val_roc:.4f}  CE={val_ce:.4f}  ACC={val_acc:.4f}")
print(f"OOD  ROC={ood_roc:.4f}  CE={ood_ce:.4f}  ACC={ood_acc:.4f}")
print(f"IID  ROC={iid_roc:.4f}  CE={iid_ce:.4f}  ACC={iid_acc:.4f}")

row = {
    "dataset":           DATASET,
    "method":            f"joint_{METHOD}",
    "best_alpha":        best_alpha,
    "best_thresh":       round(best_thresh, 3),
    "train_pos_rate":    round(TRAIN_POS_RATE, 4),
    "ood_val_pos_rate":  round(float(y_val.mean()), 4),
    "ood_test_pos_rate": round(float(y_test.mean()), 4),
    "iid_test_pos_rate": round(float(y_iid.mean()), 4),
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

out_path = os.path.join(OUT_DIR, f"tableshift_{DATASET}_joint_{METHOD}.csv")
pd.DataFrame([row]).to_csv(out_path, index=False)
print(f"\nSaved: {out_path}")

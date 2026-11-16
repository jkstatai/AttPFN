#!/usr/bin/env python3
"""Stage 2: original RT + affine/nonlinear prediction profiles (CPU-only).

RT core (_probs through ResponseTransportCalibrator) is byte-for-byte identical
 to the user's attached Stage 2. Its three-PC limit, RBF features, transport,
penalties and mixing selection are NOT changed. Only loaders/evaluation wrappers
are extended to accept named maps and the separate adaptation/calibration split.

Methods: tabpfn, distpfn_t, response_transport (old mean-shift RT on ALL original
validation labels), rt_mean_matched (same RT on the smaller calibration subset),
rt_affine (when available), rt_alignment (all learned+mean profiles), Platt controls.

New-map RT never fits on map-training labels; old full RT has the SAME total
target-label budget but a different allocation. rt_mean_matched isolates changes
in profiles at the SAME RT calibration size. Raw and DistPFN-T probabilities remain
alpha=0; all tuned thresholds are explicitly reported apart from accuracy at .5.
No test labels or true corruption details enter fitting. Test X-derived scores
are transductive inputs, as in the original RT. Pairing averages seeds within
datasets; no claims of significant improvement from software tests.

Run with --cache-dir data/joint_alignment_benchmark. Cannot read original-only
caches: new profiles require Stage 1 inference. NO torch or TabPFN needed here.
Only load trusted pickles. --allow-test-double is solely for implementation tests.
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass, asdict
import hashlib
import json
import os
from pathlib import Path
import pickle
import time
import traceback
import warnings
from typing import Any
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, softmax
from scipy.stats import t as student_t
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, log_loss, accuracy_score, balanced_accuracy_score
from threadpoolctl import threadpool_limits

_EPS = 1e-12


def _probs(p: Any, name: str) -> np.ndarray:
    a = np.asarray(p, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 2 or len(a) == 0:
        raise ValueError(f"{name} must have nonempty shape (n, 2).")
    if not np.isfinite(a).all() or (a < 0).any() or (a > 1).any():
        raise ValueError(f"{name} contains invalid probabilities.")
    if not np.allclose(a.sum(axis=1), 1.0, atol=1e-6, rtol=1e-6):
        raise ValueError(f"Rows of {name} must sum to one.")
    return a


def _labels(y: Any, n: int) -> np.ndarray:
    a = np.asarray(y).reshape(-1)
    if len(a) != n or not np.isin(a, [0, 1]).all():
        raise ValueError("Validation labels must be aligned binary 0/1 values.")
    a = a.astype(np.int64)
    if len(np.unique(a)) != 2:
        raise ValueError("Both validation classes are required for calibration.")
    return a


def _logits(p: np.ndarray) -> np.ndarray:
    return np.log(np.clip(p[:, 1], _EPS, 1)) - np.log(
        np.clip(p[:, 0], _EPS, 1)
    )


def _loss(y: np.ndarray, q: np.ndarray) -> np.ndarray:
    q = np.clip(q, _EPS, 1 - _EPS)
    return -y * np.log(q) - (1 - y) * np.log1p(-q)


def _two(q: np.ndarray) -> np.ndarray:
    return np.column_stack((1 - q, q))


def _dist_factors(p_target: np.ndarray, prior: float) -> np.ndarray:
    if not np.isfinite(prior) or not 0 < prior < 1:
        raise ValueError("y_tr_pos_rate must be strictly between zero and one.")
    pi = np.array([1 - prior, prior])
    avg = p_target.mean(axis=0)
    tau = -np.sum(avg * np.log(np.clip(pi, _EPS, 1)))
    return softmax(avg / tau) / (pi + 1e-8)


def _apply_factors(p: np.ndarray, factors: np.ndarray) -> np.ndarray:
    q = p * factors
    return q[:, 1] / q.sum(axis=1)


class _ResponseFeatures:
    """Fit scalar features and alpha contrasts on each training fold only.

    Contrasts are residualized against scalar-score features before PCA. This
    removes an approximate one-score explanation of alpha differences; it does
    NOT establish conditional independence or a causal interpretation.
    """

    def __init__(self, base_index: int, max_components: int = 3):
        self.base_index = base_index
        self.max_components = max_components

    def _scalar(self, Z: np.ndarray) -> np.ndarray:
        u = np.clip((Z[:, self.base_index] - self.mu) / self.sd, -8, 8)
        rbf = np.exp(-0.5 * ((u[:, None] - self.knots) / self.width) ** 2)
        return np.column_stack((np.ones(len(Z)), u, rbf))

    def fit(self, Z: np.ndarray) -> "_ResponseFeatures":
        z = Z[:, self.base_index]
        self.mu = float(z.mean())
        self.sd = max(float(z.std()), 1e-6)
        u = np.clip((z - self.mu) / self.sd, -8, 8)
        self.knots = np.unique(np.quantile(u, [0.1, 0.3, 0.5, 0.7, 0.9]))
        spacing = np.diff(self.knots)
        self.width = max(float(np.median(spacing)) if len(spacing) else 1., .35)
        B = self._scalar(Z)
        self.other = [j for j in range(Z.shape[1]) if j != self.base_index]
        D = Z[:, self.other] - z[:, None]
        self.coef = np.empty((B.shape[1], 0))
        self.loadings = np.empty((len(self.other), 0))
        self.response_rms = 0.0
        if len(self.other):
            penalty = np.eye(B.shape[1]) * 1e-3
            penalty[0, 0] = 1e-10
            self.coef = np.linalg.solve(B.T @ B / len(B) + penalty,
                                        B.T @ D / len(B))
            residual = D - B @ self.coef
            self.response_rms = float(np.sqrt(np.mean(residual ** 2)))
            _, singular, vt = np.linalg.svd(residual, full_matrices=False)
            if len(singular):
                cutoff = max(1e-4 * np.sqrt(len(Z)), 0.01 * singular[0])
                k = min(self.max_components, int(np.sum(singular > cutoff)))
                self.loadings = vt[:k].T
        raw = self._raw(Z)
        self.keep = raw.std(axis=0) > 1e-8
        self.scaler = None
        if self.keep.any():
            self.scaler = StandardScaler().fit(raw[:, self.keep])
        return self

    def _raw(self, Z: np.ndarray) -> np.ndarray:
        B = self._scalar(Z)
        columns = [B[:, 1:]]
        if self.loadings.shape[1]:
            D = Z[:, self.other] - Z[:, [self.base_index]]
            V = (D - B @ self.coef) @ self.loadings
            # Instance-specific response effects and score-response interactions.
            columns.extend([V, B[:, [1]] * V, V * np.abs(V)])
        return np.column_stack(columns)

    def transform(self, Z: np.ndarray) -> np.ndarray:
        raw = self._raw(Z)
        if self.scaler is None:
            return np.empty((len(Z), 0))
        return self.scaler.transform(raw[:, self.keep])


def _transport_weights(F_source: np.ndarray, F_target: np.ndarray,
                       F_holdout: np.ndarray, seed: int,
                       enabled: bool) -> tuple[np.ndarray, np.ndarray]:
    """Cross-fit a balanced source/target discriminator; do not use Y.

    Balanced domain sampling makes d/(1-d) an estimated target/source density
    ratio. Clipping trades bias for reduced variance. Source training weights
    are out-of-fold; holdout weights average the domain-model predictions.
    """
    if not enabled or F_source.shape[1] == 0:
        return np.ones(len(F_source)), np.ones(len(F_holdout))
    F = np.vstack((F_source, F_target))
    domain = np.r_[np.zeros(len(F_source), int), np.ones(len(F_target), int)]
    folds = min(3, len(F_source), len(F_target))
    if folds < 2:
        return np.ones(len(F_source)), np.ones(len(F_holdout))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    d_oof = np.zeros(len(F))
    hold_probs = []
    for tr, va in cv.split(F, domain):
        model = LogisticRegression(C=0.1, class_weight="balanced",
                                   solver="lbfgs", max_iter=1500)
        model.fit(F[tr], domain[tr])
        d_oof[va] = model.predict_proba(F[va])[:, 1]
        if len(F_holdout):
            hold_probs.append(model.predict_proba(F_holdout)[:, 1])

    def odds(d: np.ndarray) -> np.ndarray:
        d = np.clip(d, 1e-4, 1 - 1e-4)
        return np.clip(d / (1 - d), 0.1, 10.0)

    w_source = odds(d_oof[:len(F_source)])
    scale = float(w_source.mean())
    w_hold = (odds(np.mean(hold_probs, axis=0)) if len(F_holdout)
              else np.empty(0))
    return w_source / scale, w_hold / scale


def _fit_residual(F: np.ndarray, offset: np.ndarray, y: np.ndarray,
                  weights: np.ndarray, lam: float) -> np.ndarray:
    X = np.column_stack((np.ones(len(F)), F))
    reg = np.ones(X.shape[1])
    reg[0] = .1
    w = weights / weights.sum()

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        eta = offset + X @ theta
        value = np.dot(w, np.logaddexp(0, eta) - y * eta)
        value += .5 * lam * np.dot(reg * theta, theta)
        gradient = X.T @ (w * (expit(eta) - y)) + lam * reg * theta
        return float(value), gradient

    fit = minimize(objective, np.zeros(X.shape[1]), method="L-BFGS-B", jac=True,
                   options={"maxiter": 2000, "ftol": 1e-11, "gtol": 1e-7})
    if not fit.success or not np.isfinite(fit.x).all():
        raise RuntimeError(f"Residual optimizer failed: {fit.message}")
    return fit.x


def _predict(F: np.ndarray, offset: np.ndarray, theta: np.ndarray) -> np.ndarray:
    return expit(offset + theta[0] + F @ theta[1:])


class ResponseTransportCalibrator:
    """Fit one target-adapted map; access only validation labels.

    Z_source and Z_target contain raw TabPFN logits for aligned alpha outputs.
    The DistPFN offset from the UNLABELED target batch is used for both source
    risk estimation and target predictions. Using separate source and target
    offsets here would invalidate the usual importance-weighted risk identity.
    """

    def __init__(self, n_splits: int = 5, seed: int = 42,
                 lambdas: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0),
                 mixing: tuple[float, ...] = (.25, .5, .75, 1.0),
                 transport: bool = True, verbose: bool = True):
        if n_splits < 2 or not lambdas or any(x <= 0 for x in lambdas):
            raise ValueError("Use at least two folds and positive lambdas.")
        if not mixing or any(not 0 < x <= 1 for x in mixing):
            raise ValueError("Mixing coefficients must be in (0, 1].")
        self.n_splits, self.seed = n_splits, seed
        self.lambdas, self.mixing = lambdas, mixing
        self.transport, self.verbose = transport, verbose

    def fit_predict(self, Z_source: np.ndarray, y_source: np.ndarray,
                    Z_target: np.ndarray, base_index: int,
                    anchor_source: np.ndarray, anchor_target: np.ndarray,
                    groups_source=None
                    ) -> tuple[np.ndarray, np.ndarray]:
        self.features_ = None
        self.theta_ = None
        self.mix_ = 0.0
        y = _labels(y_source, len(Z_source))
        os = np.log(np.clip(anchor_source, _EPS, 1)) - np.log(
            np.clip(1 - anchor_source, _EPS, 1))
        ot = np.log(np.clip(anchor_target, _EPS, 1)) - np.log(
            np.clip(1 - anchor_target, _EPS, 1))
        nfold = min(self.n_splits, int(np.bincount(y, minlength=2).min()))
        if groups_source is not None:
            groups_source = np.asarray(groups_source)
            if groups_source.shape != y.shape:
                raise ValueError("Calibration entity IDs must align with y_val.")
            nfold = min(nfold, len(np.unique(groups_source)))
        if nfold < 2:
            warnings.warn("Too few minority-class labels; using target anchor.")
            self.summary_ = {"selected": "distpfn_t", "reason": "insufficient_labels"}
            self.oof_prob_ = anchor_source.copy()
            self.cv_results_ = []
            return anchor_source.copy(), anchor_target.copy()

        if groups_source is None:
            cv = StratifiedKFold(n_splits=nfold, shuffle=True, random_state=self.seed)
            splits = list(cv.split(Z_source, y))
        else:
            cv = StratifiedGroupKFold(n_splits=nfold, shuffle=True, random_state=self.seed)
            splits = list(cv.split(Z_source, y, groups_source))
        if any(np.unique(y[tr]).size < 2 or np.unique(y[va]).size < 2 for tr, va in splits):
            raise ValueError("A calibration CV fold lacks a class; adjust groups/folds/data.")
        oof = np.empty((len(self.lambdas), len(y)))
        oof_weights = np.empty(len(y))
        for fold, (tr, va) in enumerate(splits):
            features = _ResponseFeatures(base_index).fit(Z_source[tr])
            Ftr = features.transform(Z_source[tr])
            Fva = features.transform(Z_source[va])
            Ft = features.transform(Z_target)
            Dtr = np.column_stack((Z_source[tr, base_index], Ftr))
            Dva = np.column_stack((Z_source[va, base_index], Fva))
            Dt = np.column_stack((Z_target[:, base_index], Ft))
            wtr, wva = _transport_weights(Dtr, Dt, Dva,
                                          self.seed + fold, self.transport)
            oof_weights[va] = wva
            for j, lam in enumerate(self.lambdas):
                theta = _fit_residual(Ftr, os[tr], y[tr], wtr, lam)
                oof[j, va] = _predict(Fva, os[va], theta)

        wn = oof_weights / oof_weights.sum()
        base_risk = float(np.dot(wn, _loss(y, anchor_source)))
        best_risk, selected, gamma = base_risk, None, 0.0
        self.cv_results_ = []
        self.oof_prob_ = anchor_source.copy()
        for j, lam in enumerate(self.lambdas):
            for g in self.mixing:
                q = (1 - g) * anchor_source + g * oof[j]
                risk = float(np.dot(wn, _loss(y, q)))
                self.cv_results_.append({"lambda": lam, "mix": g,
                                         "weighted_oof_ce": risk})
                if risk < best_risk - 1e-8:
                    best_risk, selected, gamma = risk, lam, g
                    self.oof_prob_ = q.copy()

        features = _ResponseFeatures(base_index).fit(Z_source)
        self.summary_ = {
            "selected": "response_transport" if selected is not None else "distpfn_t",
            "lambda": selected, "mix": gamma,
            "weighted_oof_anchor_ce": base_risk,
            "weighted_oof_selected_ce": best_risk,
            "weighted_oof_gain": base_risk - best_risk,
            "weight_effective_n": float(1 / np.sum(wn ** 2)),
            "response_components": features.loadings.shape[1],
            "response_residual_rms": features.response_rms,
            "transport": self.transport,
        }
        if self.verbose:
            print("[response_transport]", self.summary_)
        if selected is None:
            return anchor_source.copy(), anchor_target.copy()

        Fs, Ft = features.transform(Z_source), features.transform(Z_target)
        Ds = np.column_stack((Z_source[:, base_index], Fs))
        Dt = np.column_stack((Z_target[:, base_index], Ft))
        ws, _ = _transport_weights(Ds, Dt, Ds[:0], self.seed, self.transport)
        theta = _fit_residual(Fs, os, y, ws, selected)
        self.features_, self.theta_, self.mix_ = features, theta, gamma
        qs, qt = _predict(Fs, os, theta), _predict(Ft, ot, theta)
        return ((1 - gamma) * anchor_source + gamma * qs,
                (1 - gamma) * anchor_target + gamma * qt)


    def predict_profiles(self, Z, anchor):
        """Prediction-only extension; does not refit or inspect new labels."""
        anchor = np.asarray(anchor, dtype=float)
        if self.theta_ is None:
            return anchor.copy()
        offset = np.log(np.clip(anchor, _EPS, 1)) - np.log(np.clip(1-anchor, _EPS, 1))
        q = _predict(self.features_.transform(Z), offset, self.theta_)
        return (1-self.mix_)*anchor + self.mix_*q



# -------------------- evaluation wrapper, not a changed RT algorithm ----------
SCHEMA = 'conditional_alignment_probability_benchmark_v1'


@dataclass
class EvalConfig:
    folds: int = 3
    rt_folds: int = 5
    seed: int = 42
    alpha_selection: str = 'auc'  # local training-fold AUC, not test AUC
    include_platt: bool = True
    include_ablation: bool = False
    threads: int = 2

    def check(self):
        if min(self.folds,self.rt_folds)<2 or self.threads<1:
            raise ValueError('Use >=2 calibration/RT folds and >=1 CPU thread')
        if self.alpha_selection not in ('auc','zero'): raise ValueError('Unknown alpha selection')
        return self


def plain(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    if isinstance(x,Path): return str(x)
    raise TypeError(type(x).__name__)


def atomic_json(obj,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj,indent=2,default=plain),encoding='utf-8'); os.replace(tmp,path)


def atomic_csv(frame,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    frame.to_csv(tmp,index=False,float_format='%.10f'); os.replace(tmp,path)


def validate_profiles(results,alphas,n):
    if not alphas or 0. not in alphas or len(alphas)!=len(set(alphas)):
        raise ValueError('Unique alpha grid including zero is required')
    Pv=[]; Pt=[]; nt=None
    for a in alphas:
        v=_probs(results[a]['p_val'],f'{a}: p_val'); t=_probs(results[a]['p_test'],f'{a}: p_test')
        if len(v)!=n or (nt is not None and len(t)!=nt): raise ValueError('Profile row mismatch')
        nt=len(t); Pv.append(v); Pt.append(t)
    return np.stack(Pv,axis=1),np.stack(Pt,axis=1)


def logits_profiles(P):
    return np.log(np.clip(P[:,:,1],_EPS,1))-np.log(np.clip(P[:,:,0],_EPS,1))


def best_threshold(y,q):
    y=_labels(y,len(q)); q=np.asarray(q,float)
    if not np.isfinite(q).all(): raise ValueError('Invalid threshold scores')
    ix=np.argsort(q,kind='stable'); qq,yy=q[ix],y[ix]
    ends=np.r_[np.flatnonzero(qq[1:]!=qq[:-1])+1,len(q)]
    correct=np.r_[y.sum(),y.sum()+np.cumsum(1-2*yy)[ends-1]]
    thresholds=np.r_[qq[0],np.nextafter(qq[ends-1],np.inf)]
    js=np.flatnonzero(correct==correct.max())
    return float(thresholds[js[np.argmin(np.abs(thresholds[js]-.5))]])


def metrics(y,q,threshold):
    y=np.asarray(y,int); q=np.asarray(q,float)
    return dict(roc=float(roc_auc_score(y,q)),ce=float(log_loss(y,_two(q),labels=[0,1])),
                acc_05=float(accuracy_score(y,q>=.5)),
                acc_tuned=float(accuracy_score(y,q>=threshold)),
                balanced_acc_05=float(balanced_accuracy_score(y,q>=.5)),
                balanced_acc_tuned=float(balanced_accuracy_score(y,q>=threshold)),
                threshold=float(threshold))


def fit_rt(P,y,Pt,alphas,prior,cfg,*,alpha0_only=False):
    if alpha0_only:
        k=alphas.index(0.); P=P[:,[k],:]; Pt=Pt[:,[k],:]; available=[0.]
    else: available=list(alphas)
    y=_labels(y,len(P))
    j=(0 if alpha0_only else available.index(0.))
    if not alpha0_only and cfg.alpha_selection=='auc':
        j=int(np.argmax([roc_auc_score(y,P[:,i,1]) for i in range(P.shape[1])]))
    factors=_dist_factors(Pt[:,j,:],prior)
    Z,Zt=logits_profiles(P),logits_profiles(Pt)
    av,at=_apply_factors(P[:,j,:],factors),_apply_factors(Pt[:,j,:],factors)
    m=ResponseTransportCalibrator(n_splits=cfg.rt_folds,seed=cfg.seed,verbose=False)
    _,qt=m.fit_predict(Z,y,Zt,j,av,at)
    return dict(model=m,j=j,factors=factors,alpha=float(available[j]),test_prob=qt,
                alpha0_only=alpha0_only,original_alphas=list(alphas))


def predict_rt(fit,P):
    if fit['alpha0_only']:
        P=P[:,[fit['original_alphas'].index(0.)],:]
    anchor=_apply_factors(P[:,fit['j'],:],fit['factors'])
    return fit['model'].predict_profiles(logits_profiles(P),anchor)


def fit_predictions(y_cal,results,alphas,source_prior,cfg):
    """No y_test or true shift/target-prior parameters accepted by this function."""
    cfg.check(); y=_labels(y_cal,len(y_cal))
    P,Pt=validate_profiles(results,alphas,len(y)); zero=alphas.index(0.)
    if not 0<source_prior<1: raise ValueError('Bad source prior')
    folds=min(cfg.folds,int(np.bincount(y,minlength=2).min()))
    if folds<2: raise ValueError('Insufficient target calibration labels')
    cv=StratifiedKFold(folds,shuffle=True,random_state=cfg.seed+103)
    # The test output of this formula is identical to the user's DistPFN-T.
    # Use its SAME target-batch factors on calibration for threshold selection.
    factors=_dist_factors(Pt[:,zero,:],source_prior)
    qdist_v=_apply_factors(P[:,zero,:],factors)
    qdist_t=_apply_factors(Pt[:,zero,:],factors)
    oof={'tabpfn':P[:,zero,1].copy(),'distpfn_t':qdist_v,
         'response_transport':np.empty(len(y))}
    if cfg.include_platt: oof['platt_scaling']=np.empty(len(y))
    if cfg.include_ablation: oof['response_transport_alpha0']=np.empty(len(y))
    audit=[]
    for k,(tr,va) in enumerate(cv.split(P,y)):
        rt=fit_rt(P[tr],y[tr],Pt,alphas,source_prior,cfg)
        oof['response_transport'][va]=predict_rt(rt,P[va])
        audit.append(dict(fold=k,n_train=len(tr),n_holdout=len(va),alpha=rt['alpha'],
                          rt=rt['model'].summary_))
        if cfg.include_platt:
            lr=LogisticRegression(C=1.0,solver='lbfgs',max_iter=2000)
            lr.fit(_logits(P[tr,zero,:])[:,None],y[tr])
            oof['platt_scaling'][va]=lr.predict_proba(_logits(P[va,zero,:])[:,None])[:,1]
        if cfg.include_ablation:
            r0=fit_rt(P[tr],y[tr],Pt,alphas,source_prior,cfg,alpha0_only=True)
            oof['response_transport_alpha0'][va]=predict_rt(r0,P[va])
    rt=fit_rt(P,y,Pt,alphas,source_prior,cfg)
    pred={'tabpfn':Pt[:,zero,1].copy(),'distpfn_t':qdist_t,'response_transport':rt['test_prob']}
    diag={'response_transport':rt['model'].summary_,'best_alpha':rt['alpha'],'fold_audit':audit}
    if cfg.include_platt:
        lr=LogisticRegression(C=1.0,solver='lbfgs',max_iter=2000)
        lr.fit(_logits(P[:,zero,:])[:,None],y)
        pred['platt_scaling']=lr.predict_proba(_logits(Pt[:,zero,:])[:,None])[:,1]
        diag['platt_scaling']={'slope':float(lr.coef_[0,0]),'intercept':float(lr.intercept_[0])}
    if cfg.include_ablation:
        r0=fit_rt(P,y,Pt,alphas,source_prior,cfg,alpha0_only=True)
        pred['response_transport_alpha0']=r0['test_prob']; diag['rt_alpha0']=r0['model'].summary_
    thresholds={name:best_threshold(y,q) for name,q in oof.items()}
    selection={name:metrics(y,q,thresholds[name]) for name,q in oof.items()}
    return dict(pred=pred,oof=oof,thresholds=thresholds,diagnostics=diag,
                selection_diagnostics=selection,warning='OOF tuned accuracy uses an optimized global threshold; selection diagnostic only.')


def _check_partition(n,cal,adapt):
    cal=np.asarray(cal,int); adapt=np.asarray(adapt,int)
    if cal.ndim!=1 or adapt.ndim!=1 or len(cal)==0 or len(adapt)==0:
        raise ValueError('Nonempty disjoint adaptation/calibration index arrays required')
    joined=np.r_[cal,adapt]
    if len(joined)!=n or not np.array_equal(np.sort(joined),np.arange(n)):
        raise ValueError('Adaptation/calibration must partition the original validation rows exactly')
    return cal,adapt


def _fit_named_rt(P,y,Pt,names,prior,cfg):
    """New profile-name interface; unchanged RT calculations."""
    y=_labels(y,len(P)); j=names.index('mean:0')
    if cfg.alpha_selection=='auc':
        j=int(np.argmax([roc_auc_score(y,P[:,i,1]) for i in range(P.shape[1])]))
    factors=_dist_factors(Pt[:,j,:],prior)
    Z,Zt=logits_profiles(P),logits_profiles(Pt)
    av,at=_apply_factors(P[:,j,:],factors),_apply_factors(Pt[:,j,:],factors)
    model=ResponseTransportCalibrator(n_splits=cfg.rt_folds,seed=cfg.seed,verbose=False)
    _,qt=model.fit_predict(Z,y,Zt,j,av,at)
    return dict(model=model,j=j,factors=factors,reference=names[j],test_prob=qt)


def _predict_named(fit,P):
    anchor=_apply_factors(P[:,fit['j'],:],fit['factors'])
    return fit['model'].predict_profiles(logits_profiles(P),anchor)


def _retention_diagnostic(P,fit,names):
    """How much contrast energy survives ORIGINAL RT's <=3 response PCs?"""
    Z=logits_profiles(P); feature=_ResponseFeatures(fit['j']).fit(Z)
    if not feature.other: return {}
    B=feature._scalar(Z)
    D=Z[:,feature.other]-Z[:,[fit['j']]]
    residual=D-B@feature.coef
    rec=residual@feature.loadings@feature.loadings.T
    report={}
    for j,col in enumerate(feature.other):
        energy=float(np.sum(residual[:,j]**2))
        error=float(np.sum((residual[:,j]-rec[:,j])**2))
        report[names[col]]=dict(residual_rms=float(np.sqrt(energy/len(Z))),
            fraction_reconstructed=(float(np.clip(1-error/energy,0,1)) if energy>1e-16 else None))
    return dict(n_components=feature.loadings.shape[1],by_profile=report)


def _evaluate_bank(P,y,Pt,names,prior,cfg):
    y=_labels(y,len(P))
    nf=min(cfg.folds,int(np.bincount(y,minlength=2).min()))
    if nf<2: raise ValueError('Insufficient calibration class support')
    cv=StratifiedKFold(nf,shuffle=True,random_state=cfg.seed+103)
    oof=np.empty(len(y)); audit=[]
    for k,(tr,va) in enumerate(cv.split(P,y)):
        fitted=_fit_named_rt(P[tr],y[tr],Pt,names,prior,cfg)
        oof[va]=_predict_named(fitted,P[va])
        audit.append(dict(fold=k,reference=fitted['reference'],rt=fitted['model'].summary_))
    final=_fit_named_rt(P,y,Pt,names,prior,cfg)
    th=best_threshold(y,oof)
    return dict(prob=final['test_prob'],oof=oof,threshold=th,reference=final['reference'],
        selection=metrics(y,oof,th),diagnostic=dict(rt=final['model'].summary_,fold_audit=audit,
        profile_retention=_retention_diagnostic(P,final,names)))


def fit_alignment_predictions(y_val,results,alphas,prior,cal_indices,adapt_indices,map_profiles,cfg):
    """No test labels, clean target features, corruption parameters, or true priors."""
    y=_labels(y_val,len(y_val)); cal,adapt=_check_partition(len(y),cal_indices,adapt_indices)
    # Old RT baseline is untouched and may use the entire old target-label budget.
    out=fit_predictions(y,results,alphas,prior,cfg)
    P,Pt=validate_profiles(results,alphas,len(y)); zero=alphas.index(0.)
    out['calibration_indices']={k:np.arange(len(y)) for k in out['pred']}
    out['references']={'response_transport':f"mean:{out['diagnostics']['best_alpha']:g}"}
    out['n_views']={k:len(alphas) if k=='response_transport' else 1 for k in out['pred']}
    base_names=[f'mean:{a:g}' for a in alphas]
    Pm,Ptm=P[cal],Pt
    if 'mean:0' not in base_names: raise ValueError('Missing original alpha-zero profile')
    extras={}
    for name,rec in map_profiles.items():
        family=rec['family']
        if family not in ('affine','nonlinear'): raise ValueError('Unknown learned profile family')
        if not 0<float(rec['strength'])<=1: raise ValueError('Bad map strength')
        v=_probs(rec['p_val'],name+' validation'); t=_probs(rec['p_test'],name+' test')
        if len(v)!=len(cal) or len(t)!=len(Pt): raise ValueError('Learned profile rows do not match disjoint calibration/test arrays')
        extras[name]=(v,t,family)
    if not extras: raise ValueError('No learned alignment profiles; rerun new Stage 1')
    affine_keys=sorted(k for k,v in extras.items() if v[2]=='affine')
    banks={'rt_mean_matched':[]}
    if affine_keys: banks['rt_affine']=affine_keys
    banks['rt_alignment']=sorted(extras)
    done={}
    for method,keys in banks.items():
        keytuple=tuple(keys)
        if keytuple not in done:
            pv=np.concatenate([Pm]+[extras[k][0][:,None,:] for k in keys],axis=1)
            pt=np.concatenate([Ptm]+[extras[k][1][:,None,:] for k in keys],axis=1)
            done[keytuple]=_evaluate_bank(pv,y[cal],pt,base_names+keys,prior,cfg)
        fit=done[keytuple]
        out['pred'][method]=fit['prob'].copy(); out['oof'][method]=fit['oof'].copy()
        out['thresholds'][method]=fit['threshold']; out['selection_diagnostics'][method]=fit['selection']
        out['diagnostics'][method]=fit['diagnostic']; out['references'][method]=fit['reference']
        out['n_views'][method]=len(alphas)+len(keys); out['calibration_indices'][method]=cal.copy()
    if cfg.include_platt:
        nf=min(cfg.folds,int(np.bincount(y[cal],minlength=2).min()))
        cv=StratifiedKFold(nf,shuffle=True,random_state=cfg.seed+103)
        z=_logits(P[cal,zero,:])[:,None]; zt=_logits(Pt[:,zero,:])[:,None]; oof=np.empty(len(cal))
        for tr,va in cv.split(z,y[cal]):
            lr=LogisticRegression(C=1.,solver='lbfgs',max_iter=2000).fit(z[tr],y[cal][tr])
            oof[va]=lr.predict_proba(z[va])[:,1]
        lr=LogisticRegression(C=1.,solver='lbfgs',max_iter=2000).fit(z,y[cal])
        out['pred']['platt_matched']=lr.predict_proba(zt)[:,1]; out['oof']['platt_matched']=oof
        th=best_threshold(y[cal],oof); out['thresholds']['platt_matched']=th
        out['selection_diagnostics']['platt_matched']=metrics(y[cal],oof,th)
        out['calibration_indices']['platt_matched']=cal.copy(); out['n_views']['platt_matched']=1
    out['diagnostics']['label_budget']=dict(total=len(y),map_fit=len(adapt),rt_calibration=len(cal),
        mean_full_uses_all_labels=True,mean_matched_uses_calibration_only=True)
    out['warning']+=' Learned map fitting is disjoint from every enriched-RT calibration fold. Full mean-RT uses the same total labels, differently allocated.'
    return out


def evaluate_case(obj,cfg,*,allow_test_double=False):
    if obj.get('schema')!=SCHEMA or not obj.get('complete'):
        raise ValueError('Need a COMPLETE new Stage 1 simulation cache')
    predictor=obj.get('model',{}).get('predictor')
    if predictor!='real_tabpfn' and not allow_test_double:
        raise ValueError('Not real TabPFN predictions. Test-double caches are rejected by default.')
    alphas=sorted(obj['alpha_grid'],key=float); t=time.perf_counter()
    # Deliberately pass no y_test, feature_plan, distribution, or requested target prior.
    fitted=fit_alignment_predictions(obj['y_val'],obj['results'],alphas,obj['train_pos_rate'],
            obj['cal_indices'],obj['adapt_indices'],obj['map_profiles'],cfg)
    elapsed=time.perf_counter()-t
    # First statistical use of test outcomes is AFTER all fitting/selection.
    yt=_labels(obj['y_test'],len(next(iter(fitted['pred'].values()))))
    rows=[]; rt=fitted['pred']['response_transport']; tr=fitted['thresholds']['response_transport']
    rt_correct=(rt>=tr)==yt
    for method,q in fitted['pred'].items():
        th=fitted['thresholds'][method]; m=metrics(yt,q,th)
        correct=(q>=th)==yt
        rows.append(dict(protocol_hash=obj['protocol_hash'],dataset_id=obj['dataset_id'],dataset=obj['dataset'],
                         seed=obj['seed'],family=obj['scenario']['family'],feature_level=obj['scenario']['feature_level'],
                         label_level=obj['scenario']['label_level'],method=method,predictor=predictor,
                         model_version=obj['model'].get('requested_version'),n_estimators=obj['model'].get('n_estimators'),
                         n_source=obj['n_source'],n_val=obj['n_val'],n_test=obj['n_test'],
                         source_prior=obj['train_pos_rate'],cal_prior=float(np.mean(obj['y_val'])),test_prior=float(yt.mean()),
                         best_alpha=fitted['diagnostics']['best_alpha'] if method=='response_transport' else np.nan,
                         selected_reference=fitted.get('references',{}).get(method,''),
                         n_target_labels_total=len(obj['y_val']),
                         n_map_labels=len(obj['adapt_indices']) if method in ('rt_affine','rt_alignment') else 0,
                         n_probability_calibration_labels=(len(obj['cal_indices']) if method in ('rt_mean_matched','rt_affine','rt_alignment','platt_matched') else (0 if method in ('tabpfn','distpfn_t') else len(obj['y_val']))),
                         target_labels_for_probabilities=method not in ('tabpfn','distpfn_t'),
                         target_labels_for_tuned_threshold=True,**m,
                         wrong_to_correct_vs_rt=int((correct & ~rt_correct).sum()),
                         correct_to_wrong_vs_rt=int((~correct & rt_correct).sum()),
                         max_probability_change_vs_rt=float(np.max(np.abs(q-rt))),
                         n_views=fitted.get('n_views',{}).get(method,len(alphas) if method=='response_transport' else 1),
                         stage1_fit_seconds_shared=obj.get('source_fit_seconds',np.nan),
                         stage1_profile_predict_seconds=sum(obj['results'][a].get('predict_seconds',0.) for a in alphas),
                         stage2_all_methods_seconds=elapsed,
                         cal_selection_roc=fitted['selection_diagnostics'][method]['roc'],
                         cal_selection_ce=fitted['selection_diagnostics'][method]['ce'],
                         cal_selection_acc=fitted['selection_diagnostics'][method]['acc_tuned']))
    return pd.DataFrame(rows),fitted


KEY=['protocol_hash','family','feature_level','label_level']
MEASURES=['roc','ce','acc_05','acc_tuned','balanced_acc_05','balanced_acc_tuned']


def aggregate(frame,seed=42,bootstrap_reps=2000):
    """Equal dataset weighting, paired comparisons on matched successful cases."""
    if frame.empty: return pd.DataFrame(),pd.DataFrame(),pd.DataFrame()
    unique_key=KEY+['dataset_id','seed','method']
    if frame.duplicated(unique_key).any(): raise ValueError('Duplicate run keys; refuse to overweight duplicates')
    ds=frame.groupby(KEY+['dataset_id','method'],dropna=False).agg(
        **{m:(m,'mean') for m in MEASURES},n_seeds=('seed','nunique')).reset_index()
    summary=ds.groupby(KEY+['method'],dropna=False).agg(
        **{m:(m,'mean') for m in MEASURES},
        **{m+'_sd_across_datasets':(m,'std') for m in MEASURES},
        n_datasets=('dataset_id','nunique'),min_seeds=('n_seeds','min'),max_seeds=('n_seeds','max')).reset_index()
    diffs=[]; rng=np.random.default_rng(seed)
    for focal in ('response_transport','rt_affine','rt_alignment'):
        if focal not in set(frame.method): continue
        ours=frame[frame.method==focal]
        for other in [m for m in frame.method.unique() if m!=focal]:
            ref=frame[frame.method==other]
            pair=ours.merge(ref,on=KEY+['dataset_id','seed'],suffixes=('_rt','_ref'),validate='one_to_one')
            for setting,part in pair.groupby(KEY,dropna=False):
                for measure in MEASURES:
                    gain=(part[measure+'_ref']-part[measure+'_rt'] if measure=='ce'
                          else part[measure+'_rt']-part[measure+'_ref'])
                    tmp=pd.DataFrame({'dataset_id':part.dataset_id,'gain':gain})
                    per=tmp.groupby('dataset_id')['gain'].mean().to_numpy(); n=len(per)
                    lo=hi=float('nan')
                    if n>=2 and bootstrap_reps:
                        draws=per[rng.integers(0,n,size=(bootstrap_reps,n))].mean(1)
                        lo,hi=np.quantile(draws,[.025,.975])
                    diffs.append(dict(zip(KEY,setting),comparison=f'{focal} - {other}',metric=measure,
                                      improvement_positive=True,mean_gain=float(per.mean()),
                                      mean_gain_percentage_points=float(100*per.mean()) if measure.startswith('acc') else np.nan,
                                      ci_low=float(lo),ci_high=float(hi),n_datasets=n,n_paired_runs=len(part),
                                      fraction_datasets_improved=float(np.mean(per>1e-12)),
                                      fraction_datasets_worse=float(np.mean(per<-1e-12)),
                                      min_dataset_gain=float(per.min()),max_dataset_gain=float(per.max()),
                                      ci_method='paired dataset bootstrap after seed averaging; not row/seed-independent CI'))
    return summary,ds,pd.DataFrame(diffs)


def coverage_report(root,selected_paths):
    records=[]; selected=set(map(str,selected_paths))
    for protocol_path in sorted(Path(root).rglob('protocol.json')):
        try: protocol=json.loads(protocol_path.read_text())
        except Exception: continue
        for task in protocol.get('all_tasks',[]):
            directory=protocol_path.parent/f'dataset_{task["dataset_id"]}'/f'seed_{task["seed"]}'
            status={}
            for name in ('failure.json','status.json'):
                if (directory/name).exists():
                    try: status=json.loads((directory/name).read_text())
                    except Exception: pass
            for sc in protocol['scenarios']:
                f=directory/f"{sc['family']}__f-{sc['feature_level']}__l-{sc['label_level']}.pkl"
                records.append(dict(protocol_hash=protocol['protocol_hash'],dataset_id=task['dataset_id'],
                                    seed=task['seed'],**sc,cache_exists=f.exists(),selected_for_eval=str(f) in selected,
                                    task_status=status.get('status','not_run'),reason=status.get('reason',status.get('error',''))))
    return pd.DataFrame(records)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cache-dir',default='data/joint_alignment_benchmark')
    p.add_argument('--results-dir',default='results/joint_alignment_benchmark')
    p.add_argument('--protocol',default='',help='Optional protocol hash prefix')
    p.add_argument('--ids',default=''); p.add_argument('--seeds',default='')
    p.add_argument('--folds',type=int,default=3); p.add_argument('--rt-folds',type=int,default=5)
    p.add_argument('--seed',type=int,default=42); p.add_argument('--threads',type=int,default=2)
    p.add_argument('--alpha-selection',choices=['auc','zero'],default='auc')
    p.add_argument('--no-platt',action='store_true'); p.add_argument('--include-ablation',action='store_true')
    p.add_argument('--overwrite',action='store_true'); p.add_argument('--fail-fast',action='store_true')
    p.add_argument('--allow-test-double',action='store_true',help=argparse.SUPPRESS)
    args=p.parse_args(argv)
    cfg=EvalConfig(folds=args.folds,rt_folds=args.rt_folds,seed=args.seed,threads=args.threads,
                   alpha_selection=args.alpha_selection,include_platt=not args.no_platt,
                   include_ablation=args.include_ablation).check()
    code_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    eval_hash=hashlib.sha256(json.dumps(dict(config=asdict(cfg),code=code_hash),sort_keys=True).encode()).hexdigest()[:12]
    prefix='TEST_DOUBLE_NOT_TABPFN_' if args.allow_test_double else ''
    out=Path(args.results_dir)/(prefix+'eval_'+eval_hash); out.mkdir(parents=True,exist_ok=True)
    ids=set(x for x in args.ids.split(',') if x); seeds=set(int(x) for x in args.seeds.split(',') if x)
    candidates=sorted(Path(args.cache_dir).rglob('*.pkl'))
    results=[]; selected=[]; errors=[]
    with threadpool_limits(limits=cfg.threads):
        for path in candidates:
            try:
                with path.open('rb') as f: obj=pickle.load(f)
                if not isinstance(obj,dict) or obj.get('schema')!=SCHEMA: continue
                if args.protocol and not obj['protocol_hash'].startswith(args.protocol): continue
                if ids and obj['dataset_id'] not in ids: continue
                if seeds and obj['seed'] not in seeds: continue
                if not obj.get('complete'):
                    errors.append({'file':str(path),'reason':'incomplete Stage 1'}); continue
                selected.append(path)
                caseid=hashlib.sha256((obj['protocol_hash']+obj['dataset_id']+str(obj['seed'])+
                                     path.name+obj['prediction_sha256']).encode()).hexdigest()[:20]
                dest=out/'cases'/caseid; record=dest/'metrics.csv'
                if record.exists() and (dest/'done.json').exists() and not args.overwrite:
                    results.append(pd.read_csv(record,dtype={'dataset_id':str})); continue
                print(f'Evaluating {obj["dataset"]}, seed={obj["seed"]}, {obj["scenario"]}',flush=True)
                frame,fitted=evaluate_case(obj,cfg,allow_test_double=args.allow_test_double)
                dest.mkdir(parents=True,exist_ok=True)
                atomic_csv(frame,record)
                atomic_json(dict(diagnostics=fitted['diagnostics'],selection=fitted['selection_diagnostics'],
                                 warning=fitted['warning'],cache_file=str(path),config=asdict(cfg),code_sha256=code_hash),dest/'diagnostics.json')
                arrays={'y_test':obj['y_test'],'y_val':obj['y_val'],'row_ids_test':obj['row_ids_test'],
                        'row_ids_val':obj['row_ids_val'],
                        'row_ids_map_adapt':np.asarray(obj['row_ids_val'])[obj['adapt_indices']],
                        'row_ids_rt_calibration':np.asarray(obj['row_ids_val'])[obj['cal_indices']]}
                for m,q in fitted['pred'].items():
                    arrays[m+'_test']=q; arrays[m+'_cal_oof']=fitted['oof'][m]
                    arrays[m+'_threshold']=np.array(fitted['thresholds'][m])
                    arrays[m+'_cal_indices']=fitted['calibration_indices'][m]
                np.savez_compressed(dest/'predictions.npz',**arrays)
                atomic_json({'complete':True,'predictor':obj['model']['predictor']},dest/'done.json')
                results.append(frame)
            except Exception as exc:
                traceback.print_exc(); errors.append({'file':str(path),'reason':repr(exc)})
                if args.fail_fast: raise
    atomic_json(errors,out/'evaluation_errors.json')
    atomic_csv(coverage_report(args.cache_dir,selected),out/'coverage.csv')
    if not results:
        raise RuntimeError(f'No complete runs evaluated. See {out}/evaluation_errors.json. No results fabricated.')
    frame=pd.concat(results,ignore_index=True)
    summary,ds,diffs=aggregate(frame,args.seed)
    atomic_csv(frame,out/'all_runs.csv'); atomic_csv(ds,out/'per_dataset_summary.csv')
    atomic_csv(summary,out/'summary.csv'); atomic_csv(diffs,out/'paired_differences.csv')
    # A balanced panel for severity comparisons; ordinary summaries can have missing cells.
    needed=set(map(tuple,frame[KEY].drop_duplicates().to_numpy()))
    allrows=[]
    for protocol,g in frame.groupby('protocol_hash'):
        settings=set(map(tuple,g[['family','feature_level','label_level']].drop_duplicates().to_numpy()))
        valid=[]
        for (did,seed),h in g.groupby(['dataset_id','seed']):
            present=set(map(tuple,h[['family','feature_level','label_level']].drop_duplicates().to_numpy()))
            if present==settings: valid.append((did,seed))
        mask=np.array([(d,s) in set(valid) for d,s in zip(g.dataset_id,g.seed)])
        allrows.append(g.loc[mask])
    panel=pd.concat(allrows,ignore_index=True) if allrows else frame.iloc[:0]
    panel_summary,_,_=aggregate(panel,args.seed)
    atomic_csv(panel_summary,out/'summary_complete_observed_panel.csv')
    atomic_json(dict(config=asdict(cfg),stage2_sha256=code_hash,n_evaluated_cases=len(frame[['protocol_hash','dataset_id','seed','family','feature_level','label_level']].drop_duplicates()),
                     n_errors=len(errors),notes=['Only binary datasets; report Stage 1 support exclusions.',
                     'Source context and fixed ensemble count are shared by all methods.',
                     'RT and Platt use target calibration labels; raw TabPFN/DistPFN-T do not for probability fitting.',
                     'All tuned thresholds use calibration labels. acc_05 is reported separately.',
                     'Corruption families are synthetic measurement/dependence changes, not all real-world feature shifts.',
                      'Map fitting uses a disjoint adaptation subset; enriched RT uses only remaining calibration labels.',
                      'response_transport uses all validation labels: same total budget, different label allocation.',
                      'rt_mean_matched shares the exact enriched-RT calibration observations.',
                      'Default three response PCs remain unchanged; additional profiles can be discarded by PCA.',
                     'No-shift sampling and finite-source model error can still produce score differences.',
                     'Complete observed panel means all settings represented among loaded caches; consult coverage.csv for planned but absent settings.']),out/'evaluation_manifest.json')
    print('\n'+summary.to_string(index=False))
    print('\nSummary:',out/'summary.csv')
    print('Paired differences:',out/'paired_differences.csv')
    if args.allow_test_double: print('WARNING: TEST-DOUBLE OUTPUTS ARE NOT TABPFN RESULTS.')
    if errors: print(f'{len(errors)} missing/failed caches recorded; do not silently drop failures from paper reporting.')


if __name__=='__main__': main()

# END OF COMPLETE STAGE 2 FILE — all functions included above.

#!/usr/bin/env python3
"""Stage 2 (CPU): evaluate cached REAL TabPFN joint-shift simulations + NEW OT methods.

Reads the cache written by eval_save_probs_tableshift_joint_shift_ot.py.

Methods (all scored on the same rows, thresholds and folds):
  tabpfn              raw TabPFN at alpha=0                         (unchanged)
  distpfn_t           batch-average DistPFN-T on alpha=0             (unchanged)
  response_transport  original RT on the 12 alpha views              (unchanged)
  platt_scaling       Platt control with the same calibration labels (unchanged)
  rt_ot               NEW ablation: same RT on 12 alpha views + 5 optimal-transport
                      (Bures-Wasserstein) views; anchor chosen among all 17 views
  rt_ot_rot           NEW method: rt_ot + rotation features from the slope views,
                      phi_kl = G_k c_l - G_l c_k (k<l) and G_k, appended to the RT
                      response features inside the same weighted logistic fit.
  rt_safe             FINAL method: rt_ot_rot behind a safety layer built for small
                      calibration sets (see safe_layer). Uses DistPFN-T unless the
                      out-of-fold calibration evidence says NEW ranks better:
                        1. needs >= 20 calibration rows in the smaller class;
                        2. shrinkage: logit q = logit q_D + w (logit q_NEW - logit q_D),
                           w in {.25,.5,.75,1} picked on out-of-fold calibration loss;
                        3. adopt w only if its gain beats 1 standard error (z = 1).
                      The loss is cross-entropy after a Platt refit of each score, so
                      fixing the class balance (label shift) does not count as a gain;
                      only better ranking does (ROC / tuned accuracy are ranking metrics).
  rt_safe_strict      ablation: z = 1.645 (one-sided 5% test) instead of 1
  rt_safe_full        ablation: all-or-nothing (w = 1 only), no shrinkage
  rt_safe_nogate      ablation: shrinkage only, adopt the best w without the test (z = 0)

The RT core (_probs through ResponseTransportCalibrator) is byte-for-byte the code of
eval_tableshift_joint_shift.py, so tabpfn / distpfn_t / response_transport /
platt_scaling reproduce Table 1 from identical Stage 1 inputs. The new methods use
ResponseTransportCalibratorPlus, a subclass that only appends the extra features.
The rt_safe* methods refit nothing: they only combine the saved out-of-fold and test
predictions of distpfn_t and rt_ot_rot, so all other methods are unchanged.

Model/threshold/view selection never reads test outcomes. Each outer calibration
fold refits every method using only that fold's training labels; the final fit uses
all calibration labels. Accuracy is reported at 0.5 and at an OOF-selected threshold.
Aggregates weight datasets equally after averaging seeds; paired CIs bootstrap datasets.

--workers N evaluates N cache files in parallel (default: SLURM_CPUS_PER_TASK or 1).
Finished cases are skipped on rerun, so a timed-out job can simply be resubmitted.
Only load trusted pickle files. This file does not import torch/tabpfn/OpenML.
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



class ResponseTransportCalibratorPlus(ResponseTransportCalibrator):
    """NEW methods only: ResponseTransportCalibrator plus precomputed extra features.

    Same algorithm as the parent (folds, response features, transport weights,
    penalties, mixing grid, DistPFN-T fallback). The only change: per-row extra
    features E (the OT rotation features) are standardized on each training fold and
    appended to the response features. With E=None or zero columns the unchanged
    parent fit_predict/predict_profiles are called.
    """

    def fit_predict(self, Z_source, y_source, Z_target, base_index,
                    anchor_source, anchor_target, groups_source=None,
                    E_source=None, E_target=None):
        self.extra_scaler_ = None
        if E_source is None or np.asarray(E_source).ndim != 2 or np.asarray(E_source).shape[1] == 0:
            return super().fit_predict(Z_source, y_source, Z_target, base_index,
                                       anchor_source, anchor_target, groups_source)
        E_source = np.asarray(E_source, float); E_target = np.asarray(E_target, float)
        if len(E_source) != len(Z_source) or len(E_target) != len(Z_target) or E_source.shape[1] != E_target.shape[1]:
            raise ValueError("Extra features must align with calibration/test rows.")
        if not (np.isfinite(E_source).all() and np.isfinite(E_target).all()):
            raise ValueError("Nonfinite extra features.")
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

        def stack(features, scaler, Z, E):
            return np.column_stack((features.transform(Z), scaler.transform(E)))

        oof = np.empty((len(self.lambdas), len(y)))
        oof_weights = np.empty(len(y))
        for fold, (tr, va) in enumerate(splits):
            features = _ResponseFeatures(base_index).fit(Z_source[tr])
            scaler = StandardScaler().fit(E_source[tr])
            Ftr = stack(features, scaler, Z_source[tr], E_source[tr])
            Fva = stack(features, scaler, Z_source[va], E_source[va])
            Ft = stack(features, scaler, Z_target, E_target)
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
        scaler = StandardScaler().fit(E_source)
        self.summary_ = {
            "selected": "response_transport" if selected is not None else "distpfn_t",
            "lambda": selected, "mix": gamma,
            "weighted_oof_anchor_ce": base_risk,
            "weighted_oof_selected_ce": best_risk,
            "weighted_oof_gain": base_risk - best_risk,
            "weight_effective_n": float(1 / np.sum(wn ** 2)),
            "response_components": features.loadings.shape[1],
            "response_residual_rms": features.response_rms,
            "extra_features": int(E_source.shape[1]),
            "transport": self.transport,
        }
        if self.verbose:
            print("[response_transport_plus]", self.summary_)
        if selected is None:
            return anchor_source.copy(), anchor_target.copy()

        Fs, Ft = stack(features, scaler, Z_source, E_source), stack(features, scaler, Z_target, E_target)
        Ds = np.column_stack((Z_source[:, base_index], Fs))
        Dt = np.column_stack((Z_target[:, base_index], Ft))
        ws, _ = _transport_weights(Ds, Dt, Ds[:0], self.seed, self.transport)
        theta = _fit_residual(Fs, os, y, ws, selected)
        self.features_, self.theta_, self.mix_ = features, theta, gamma
        self.extra_scaler_ = scaler
        qs, qt = _predict(Fs, os, theta), _predict(Ft, ot, theta)
        return ((1 - gamma) * anchor_source + gamma * qs,
                (1 - gamma) * anchor_target + gamma * qt)

    def predict_profiles(self, Z, anchor, E=None):
        """Prediction-only extension; does not refit or inspect new labels."""
        if getattr(self, 'extra_scaler_', None) is None:
            return super().predict_profiles(Z, anchor)
        anchor = np.asarray(anchor, dtype=float)
        if self.theta_ is None:
            return anchor.copy()
        offset = np.log(np.clip(anchor, _EPS, 1)) - np.log(np.clip(1-anchor, _EPS, 1))
        F = np.column_stack((self.features_.transform(Z), self.extra_scaler_.transform(np.asarray(E, float))))
        q = _predict(F, offset, self.theta_)
        return (1-self.mix_)*anchor + self.mix_*q

# -------------------- evaluation wrapper, not a changed RT algorithm ----------
SCHEMA = 'joint_shift_ot_probability_benchmark_v1'


@dataclass
class EvalConfig:
    folds: int = 3
    rt_folds: int = 5
    seed: int = 42
    alpha_selection: str = 'auc'  # local training-fold AUC, not test AUC
    include_platt: bool = True
    include_ablation: bool = False
    include_ot: bool = True       # NEW methods rt_ot and rt_ot_rot
    threads: int = 2
    include_safe: bool = True     # FINAL method rt_safe (+ ablations); needs include_ot
    safe_z: float = 1.0           # adopt only if gain > safe_z x standard error
    safe_min_events: int = 20     # minimum calibration rows in the smaller class
    safe_weights: tuple = (0.25, 0.5, 0.75, 1.0)

    def check(self):
        if min(self.folds,self.rt_folds)<2 or self.threads<1:
            raise ValueError('Use >=2 calibration/RT folds and >=1 CPU thread')
        if self.alpha_selection not in ('auc','zero'): raise ValueError('Unknown alpha selection')
        w=tuple(float(x) for x in self.safe_weights)
        if (not w or any(not 0<x<=1 for x in w) or list(w)!=sorted(set(w))
                or self.safe_z<0 or self.safe_min_events<2):
            raise ValueError('safe_weights must be increasing in (0,1]; safe_z>=0; safe_min_events>=2')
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


# -------------------- NEW: optimal-transport views and rotation features --------
NEW_METHODS=('rt_ot','rt_ot_rot')


def validate_ot_profiles(ot_profiles,n,nt):
    keys=sorted(ot_profiles,key=float)
    if not keys: raise ValueError('No OT profiles in this cache file')
    Pv=[]; Pt=[]
    for a in keys:
        v=_probs(ot_profiles[a]['p_val'],f'OT {a}: p_val'); t=_probs(ot_profiles[a]['p_test'],f'OT {a}: p_test')
        if len(v)!=n or len(t)!=nt: raise ValueError('OT profile row mismatch')
        Pv.append(v); Pt.append(t)
    return np.stack(Pv,axis=1),np.stack(Pt,axis=1),[f'ot{float(a):g}' for a in keys]


def rotation_features(slope_profiles,slope_coords,n,nt):
    """phi_kl = G_k c_l - G_l c_k (k<l), plus G_k.

    G_k = [logit p(x*+h d_k) - logit p(x*-h d_k)] / 2h is TabPFN's directional
    derivative along changed direction k at x* = T_1(x); c_k is the whitened
    coordinate of x* along k. Both were computed label-free in Stage 1.
    """
    keys=sorted(slope_profiles)
    if not keys or slope_coords is None: return np.zeros((n,0)),np.zeros((nt,0))
    h=float(slope_coords['step'])
    def build(split,count):
        C=np.asarray(slope_coords[split],float)
        if C.shape!=(count,len(keys)): raise ValueError('Slope coordinate shape mismatch')
        G=np.column_stack([(_logits(_probs(slope_profiles[k][f'p_{split}_plus'],f'slope {k} plus'))
                            -_logits(_probs(slope_profiles[k][f'p_{split}_minus'],f'slope {k} minus')))/(2*h)
                           for k in keys])
        if len(G)!=count: raise ValueError('Slope profile row mismatch')
        m=G.shape[1]
        cols=[G[:,a]*C[:,b]-G[:,b]*C[:,a] for a in range(m) for b in range(a+1,m)]
        cols+=[G[:,a] for a in range(m)]
        return np.column_stack(cols)
    return build('val',n),build('test',nt)


def fit_rt_plus(P,y,Pt,labels,prior,cfg,E=None,Et=None):
    """RT on an extended view set (12 alpha + OT views), optionally with extra features."""
    y=_labels(y,len(P))
    j=labels.index(0.)
    if cfg.alpha_selection=='auc':
        j=int(np.argmax([roc_auc_score(y,P[:,i,1]) for i in range(P.shape[1])]))
    factors=_dist_factors(Pt[:,j,:],prior)
    Z,Zt=logits_profiles(P),logits_profiles(Pt)
    av,at=_apply_factors(P[:,j,:],factors),_apply_factors(Pt[:,j,:],factors)
    m=ResponseTransportCalibratorPlus(n_splits=cfg.rt_folds,seed=cfg.seed,verbose=False)
    _,qt=m.fit_predict(Z,y,Zt,j,av,at,E_source=E,E_target=Et)
    return dict(model=m,j=j,factors=factors,view=labels[j],test_prob=qt)


def predict_rt_plus(fit,P,E=None):
    anchor=_apply_factors(P[:,fit['j'],:],fit['factors'])
    return fit['model'].predict_profiles(logits_profiles(P),anchor,E)


# -------------------- FINAL: safety layer for small calibration sets -------------
# name: (z, weights); None means "use the EvalConfig value".
SAFE_VARIANTS={'rt_safe':(None,None),'rt_safe_strict':(1.645,None),
               'rt_safe_full':(None,(1.0,)),'rt_safe_nogate':(0.0,None)}
SAFE_METHODS=tuple(SAFE_VARIANTS)


def _logit1(q):
    q=np.clip(np.asarray(q,float),_EPS,1-_EPS)
    return np.log(q)-np.log1p(-q)


def _platt_ce_rows(y,s,ridge=1e-6,iters=100):
    """Per-row cross-entropy after refitting y ~ a + b*s on these rows (Newton).

    The refit removes calibration differences (class balance, scale), so comparing
    two scores with this loss compares how well they RANK the rows.
    """
    s=np.asarray(s,float); X=np.column_stack((np.ones_like(s),s)); w=np.array([0.,1.])
    def total(w): return float(_loss(y,expit(X@w)).sum()+.5*ridge*(w@w))
    cur=total(w)
    for _ in range(iters):
        p=expit(X@w)
        g=X.T@(p-y)+ridge*w
        H=(X*(p*(1-p))[:,None]).T@X+ridge*np.eye(2)
        step=np.linalg.solve(H,g); t=1.
        while t>1e-8 and total(w-t*step)>cur+1e-12: t/=2
        w=w-t*step; new=total(w)
        if cur-new<1e-10: break
        cur=new
    return _loss(y,expit(X@w))


def safe_layer(y,base_oof,new_oof,base_test,new_test,*,z,weights,min_events):
    """Shrink NEW toward DistPFN-T and adopt it only with enough calibration evidence.

    Uses calibration labels and OUT-OF-FOLD calibration predictions only:
      1. fewer than min_events rows in the smaller class -> DistPFN-T (no adaptation);
      2. for each w, score s_w = logit q_D + w (logit q_NEW - logit q_D); pick the w with
         the lowest mean Platt-refit cross-entropy (ties -> smaller w);
      3. d_i = loss_i(DistPFN-T) - loss_i(s_w); adopt w if mean(d) > z * sd(d)/sqrt(n),
         otherwise DistPFN-T. Small n -> large standard error -> stays with DistPFN-T.
    Returns calibration OOF predictions, test predictions and a diagnostics dict.
    """
    y=_labels(y,len(base_oof)); events=int(np.bincount(y,minlength=2).min())
    lb,ln=_logit1(base_oof),_logit1(new_oof)
    base_loss=_platt_ce_rows(y,lb); best=None
    for w in weights:
        loss=_platt_ce_rows(y,lb+w*(ln-lb))
        if best is None or loss.mean()<best[0]-1e-12: best=(float(loss.mean()),float(w),loss)
    _,w_best,loss=best
    d=base_loss-loss; gain=float(d.mean()); se=float(d.std(ddof=1)/np.sqrt(len(d)))
    enough=events>=min_events
    adopted=bool(enough and gain>z*se)
    w=w_best if adopted else 0.
    if w==0.:
        q_oof,q_test=np.asarray(base_oof,float).copy(),np.asarray(base_test,float).copy()
    elif w==1.:
        q_oof,q_test=np.asarray(new_oof,float).copy(),np.asarray(new_test,float).copy()
    else:
        q_oof=expit(lb+w*(ln-lb))
        lbt,lnt=_logit1(base_test),_logit1(new_test)
        q_test=expit(lbt+w*(lnt-lbt))
    info=dict(weight=float(w),best_weight=w_best,gain=gain,se=se,z_used=float(z),
              z_score=gain/se if se>0 else float('nan'),events=events,
              enough_events=bool(enough),adopted=adopted)
    return q_oof,q_test,info


def fit_predictions(y_cal,results,alphas,source_prior,cfg,ot=None):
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
    use_ot=cfg.include_ot and ot is not None
    if use_ot:
        Po,Pto,ot_labels=validate_ot_profiles(ot['ot_profiles'],len(y),len(Pt))
        PA=np.concatenate((P,Po),axis=1); PtA=np.concatenate((Pt,Pto),axis=1)
        view_labels=list(alphas)+ot_labels
        E,Et=rotation_features(ot.get('slope_profiles') or {},ot.get('slope_coords'),len(y),len(Pt))
        for m in NEW_METHODS: oof[m]=np.empty(len(y))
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
        if use_ot:
            r1=fit_rt_plus(PA[tr],y[tr],PtA,view_labels,source_prior,cfg)
            oof['rt_ot'][va]=predict_rt_plus(r1,PA[va])
            r2=fit_rt_plus(PA[tr],y[tr],PtA,view_labels,source_prior,cfg,E[tr],Et)
            oof['rt_ot_rot'][va]=predict_rt_plus(r2,PA[va],E[va])
            audit[-1].update(rt_ot_view=str(r1['view']),rt_ot_rot_view=str(r2['view']),
                             rt_ot=r1['model'].summary_,rt_ot_rot=r2['model'].summary_)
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
    if use_ot:
        r1=fit_rt_plus(PA,y,PtA,view_labels,source_prior,cfg)
        r2=fit_rt_plus(PA,y,PtA,view_labels,source_prior,cfg,E,Et)
        pred['rt_ot']=r1['test_prob']; pred['rt_ot_rot']=r2['test_prob']
        diag['rt_ot']=dict(view=str(r1['view']),summary=r1['model'].summary_,n_views=len(view_labels))
        diag['rt_ot_rot']=dict(view=str(r2['view']),summary=r2['model'].summary_,n_views=len(view_labels),
                               n_extra_features=int(E.shape[1]))
        if cfg.include_safe:
            for name,(z,weights) in SAFE_VARIANTS.items():
                qo,qt,info=safe_layer(y,oof['distpfn_t'],oof['rt_ot_rot'],pred['distpfn_t'],pred['rt_ot_rot'],
                                      z=cfg.safe_z if z is None else z,
                                      weights=tuple(cfg.safe_weights) if weights is None else weights,
                                      min_events=cfg.safe_min_events)
                oof[name]=qo; pred[name]=qt; diag[name]=info
    thresholds={name:best_threshold(y,q) for name,q in oof.items()}
    selection={name:metrics(y,q,thresholds[name]) for name,q in oof.items()}
    return dict(pred=pred,oof=oof,thresholds=thresholds,diagnostics=diag,
                selection_diagnostics=selection,warning='OOF tuned accuracy uses an optimized global threshold; selection diagnostic only.')


def _view_info(method,fitted,alphas):
    """best_alpha (float, NaN for an OT view), best_view (label) and number of views."""
    d=fitted['diagnostics']
    if method in SAFE_METHODS:
        return _view_info('rt_ot_rot',fitted,alphas) if d[method]['weight']>0 else (0.,'0',1)
    if method=='response_transport':
        return float(d['best_alpha']),f"{float(d['best_alpha']):g}",len(alphas)
    if method in NEW_METHODS:
        view=d[method]['view']
        try: a=float(view); label=f'{a:g}'
        except ValueError: a=float('nan'); label=view
        return a,label,d[method]['n_views']
    return 0.,'0',1


def _safe_columns(info):
    """Per-row record of the safety decision (NaN for methods without one)."""
    keys=('weight','gain','se','events')
    return {f'safe_{k}':(float(info[k]) if info else np.nan) for k in keys}


def evaluate_case(obj,cfg,*,allow_test_double=False):
    if obj.get('schema')!=SCHEMA or not obj.get('complete'):
        raise ValueError('Need a COMPLETE OT Stage 1 cache (eval_save_probs_tableshift_joint_shift_ot.py)')
    predictor=obj.get('model',{}).get('predictor')
    if predictor!='real_tabpfn' and not allow_test_double:
        raise ValueError('Not real TabPFN predictions. Test-double caches are rejected by default.')
    alphas=sorted(obj['alpha_grid'],key=float); t=time.perf_counter()
    # Deliberately pass no y_test, feature_plan, distribution, or requested target prior.
    ot=dict(ot_profiles=obj.get('ot_profiles') or {},slope_profiles=obj.get('slope_profiles') or {},
            slope_coords=obj.get('slope_coords'))
    fitted=fit_predictions(obj['y_val'],obj['results'],alphas,obj['train_pos_rate'],cfg,ot=ot)
    elapsed=time.perf_counter()-t
    # First statistical use of test outcomes is AFTER all fitting/selection.
    yt=_labels(obj['y_test'],len(next(iter(fitted['pred'].values()))))
    rows=[]; rt=fitted['pred']['response_transport']; tr=fitted['thresholds']['response_transport']
    rt_correct=(rt>=tr)==yt
    ot_state=obj.get('ot_state') or {}
    stage1_ot_seconds=(sum(v.get('predict_seconds',0.) for v in (obj.get('ot_profiles') or {}).values())
                       +sum(v.get('predict_seconds',0.) for v in (obj.get('slope_profiles') or {}).values()))
    for method,q in fitted['pred'].items():
        th=fitted['thresholds'][method]; m=metrics(yt,q,th)
        correct=(q>=th)==yt
        best_alpha,best_view,n_views=_view_info(method,fitted,alphas)
        rows.append(dict(protocol_hash=obj['protocol_hash'],dataset_id=obj['dataset_id'],dataset=obj['dataset'],
                         seed=obj['seed'],family=obj['scenario']['family'],feature_level=obj['scenario']['feature_level'],
                         label_level=obj['scenario']['label_level'],method=method,predictor=predictor,
                         model_version=obj['model'].get('requested_version'),n_estimators=obj['model'].get('n_estimators'),
                         n_source=obj['n_source'],n_val=obj['n_val'],n_test=obj['n_test'],
                         source_prior=obj['train_pos_rate'],cal_prior=float(np.mean(obj['y_val'])),test_prior=float(yt.mean()),
                         best_alpha=best_alpha,best_view=best_view,
                         target_labels_for_probabilities=method not in ('tabpfn','distpfn_t'),
                         target_labels_for_tuned_threshold=True,**m,
                         wrong_to_correct_vs_rt=int((correct & ~rt_correct).sum()),
                         correct_to_wrong_vs_rt=int((~correct & rt_correct).sum()),
                         max_probability_change_vs_rt=float(np.max(np.abs(q-rt))),
                         n_views=n_views,
                         ot_directions=int(ot_state.get('n_directions',0)),
                         n_extra_features=int(fitted['diagnostics'].get('rt_ot_rot',{}).get('n_extra_features',0)) if method=='rt_ot_rot' else 0,
                         stage1_fit_seconds_shared=obj.get('source_fit_seconds',np.nan),
                         stage1_profile_predict_seconds=sum(obj['results'][a].get('predict_seconds',0.) for a in alphas),
                         stage1_ot_predict_seconds=stage1_ot_seconds,
                         stage2_all_methods_seconds=elapsed,
                         cal_selection_roc=fitted['selection_diagnostics'][method]['roc'],
                         cal_selection_ce=fitted['selection_diagnostics'][method]['ce'],
                         cal_selection_acc=fitted['selection_diagnostics'][method]['acc_tuned'],
                         **_safe_columns(fitted['diagnostics'].get(method) if method in SAFE_METHODS else None)))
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
    present=list(frame.method.unique())
    for ours_name in [m for m in ('response_transport',)+NEW_METHODS+SAFE_METHODS if m in present]:
        ours=frame[frame.method==ours_name]
        for other in [m for m in present if m!=ours_name]:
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
                    diffs.append(dict(zip(KEY,setting),comparison=f'{ours_name} - {other}',metric=measure,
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


def _evaluate_one(task):
    """Evaluate one cache file (runs in a worker process when --workers > 1)."""
    path,opts,cfg_dict,out,code_hash=task
    cfg=EvalConfig(**cfg_dict); path=Path(path); out=Path(out)
    try:
        with threadpool_limits(limits=cfg.threads):
            with path.open('rb') as f: obj=pickle.load(f)
            if not isinstance(obj,dict) or obj.get('schema')!=SCHEMA: return ('skip',str(path),None)
            if opts['protocol'] and not obj['protocol_hash'].startswith(opts['protocol']): return ('skip',str(path),None)
            if opts['ids'] and obj['dataset_id'] not in opts['ids']: return ('skip',str(path),None)
            if opts['seeds'] and obj['seed'] not in opts['seeds']: return ('skip',str(path),None)
            if not obj.get('complete'):
                return ('error',str(path),{'file':str(path),'reason':'incomplete Stage 1'})
            caseid=hashlib.sha256((obj['protocol_hash']+obj['dataset_id']+str(obj['seed'])+
                                 path.name+obj['prediction_sha256']).encode()).hexdigest()[:20]
            dest=out/'cases'/caseid; record=dest/'metrics.csv'
            if record.exists() and (dest/'done.json').exists() and not opts['overwrite']:
                return ('ok',str(path),pd.read_csv(record,dtype={'dataset_id':str}))
            print(f'Evaluating {obj["dataset"]}, seed={obj["seed"]}, {obj["scenario"]}',flush=True)
            frame,fitted=evaluate_case(obj,cfg,allow_test_double=opts['allow_test_double'])
            dest.mkdir(parents=True,exist_ok=True)
            atomic_csv(frame,record)
            atomic_json(dict(diagnostics=fitted['diagnostics'],selection=fitted['selection_diagnostics'],
                             warning=fitted['warning'],cache_file=str(path),config=asdict(cfg),code_sha256=code_hash),dest/'diagnostics.json')
            arrays={'y_test':obj['y_test'],'y_val':obj['y_val'],'row_ids_test':obj['row_ids_test'],
                    'row_ids_val':obj['row_ids_val']}
            for m,q in fitted['pred'].items():
                arrays[m+'_test']=q; arrays[m+'_cal_oof']=fitted['oof'][m]
                arrays[m+'_threshold']=np.array(fitted['thresholds'][m])
            np.savez_compressed(dest/'predictions.npz',**arrays)
            atomic_json({'complete':True,'predictor':obj['model']['predictor']},dest/'done.json')
            return ('ok',str(path),frame)
    except Exception as exc:
        traceback.print_exc()
        if opts['fail_fast']: raise
        return ('failed',str(path),{'file':str(path),'reason':repr(exc)})


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cache-dir',default='data/joint_shift_ot')
    p.add_argument('--results-dir',default='results/joint_shift_ot')
    p.add_argument('--protocol',default='',help='Optional protocol hash prefix')
    p.add_argument('--ids',default=''); p.add_argument('--seeds',default='')
    p.add_argument('--folds',type=int,default=3); p.add_argument('--rt-folds',type=int,default=5)
    p.add_argument('--seed',type=int,default=42); p.add_argument('--threads',type=int,default=2)
    p.add_argument('--alpha-selection',choices=['auc','zero'],default='auc')
    p.add_argument('--no-platt',action='store_true'); p.add_argument('--include-ablation',action='store_true')
    p.add_argument('--no-ot',action='store_true',help='skip the new rt_ot / rt_ot_rot methods (and rt_safe)')
    p.add_argument('--no-safe',action='store_true',help='skip the rt_safe methods')
    p.add_argument('--safe-z',type=float,default=1.0,help='rt_safe adopts NEW only if gain > z x SE')
    p.add_argument('--safe-min-events',type=int,default=20,help='rt_safe needs this many rows in the smaller calibration class')
    p.add_argument('--workers',type=int,default=0,help='parallel cache files; 0 = SLURM_CPUS_PER_TASK // threads')
    p.add_argument('--overwrite',action='store_true'); p.add_argument('--fail-fast',action='store_true')
    p.add_argument('--allow-test-double',action='store_true',help=argparse.SUPPRESS)
    args=p.parse_args(argv)
    cfg=EvalConfig(folds=args.folds,rt_folds=args.rt_folds,seed=args.seed,threads=args.threads,
                   alpha_selection=args.alpha_selection,include_platt=not args.no_platt,
                   include_ablation=args.include_ablation,include_ot=not args.no_ot,
                   include_safe=not args.no_safe,safe_z=args.safe_z,safe_min_events=args.safe_min_events).check()
    workers=args.workers or max(1,int(os.environ.get('SLURM_CPUS_PER_TASK','1'))//cfg.threads)
    code_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    eval_hash=hashlib.sha256(json.dumps(dict(config=asdict(cfg),code=code_hash),sort_keys=True).encode()).hexdigest()[:12]
    prefix='TEST_DOUBLE_NOT_TABPFN_' if args.allow_test_double else ''
    out=Path(args.results_dir)/(prefix+'eval_'+eval_hash); out.mkdir(parents=True,exist_ok=True)
    opts=dict(protocol=args.protocol,ids=set(x for x in args.ids.split(',') if x),
              seeds=set(int(x) for x in args.seeds.split(',') if x),overwrite=args.overwrite,
              fail_fast=args.fail_fast,allow_test_double=args.allow_test_double)
    candidates=sorted(Path(args.cache_dir).rglob('*.pkl'))
    print(f'Output directory: {out}\n{len(candidates)} cache files; workers={workers}, threads per worker={cfg.threads}',flush=True)
    tasks=[(str(path),opts,asdict(cfg),str(out),code_hash) for path in candidates]
    if workers<=1:
        outcomes=[_evaluate_one(task) for task in tasks]
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as pool:
            outcomes=list(pool.map(_evaluate_one,tasks,chunksize=1))
    results=[]; selected=[]; errors=[]
    for status,path,payload in outcomes:   # same order as candidates
        if status=='ok': selected.append(Path(path)); results.append(payload)
        elif status=='failed': selected.append(Path(path)); errors.append(payload)
        elif status=='error': errors.append(payload)
    atomic_json(errors,out/'evaluation_errors.json')
    atomic_csv(coverage_report(args.cache_dir,selected),out/'coverage.csv')
    if not results:
        raise RuntimeError(f'No complete runs evaluated. See {out}/evaluation_errors.json. No results fabricated.')
    frame=pd.concat(results,ignore_index=True)
    summary,ds,diffs=aggregate(frame,args.seed)
    atomic_csv(frame,out/'all_runs.csv'); atomic_csv(ds,out/'per_dataset_summary.csv')
    atomic_csv(summary,out/'summary.csv'); atomic_csv(diffs,out/'paired_differences.csv')
    # A balanced panel for severity comparisons; ordinary summaries can have missing cells.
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
                     'RT, rt_ot, rt_ot_rot and Platt use target calibration labels; raw TabPFN/DistPFN-T do not for probability fitting.',
                     'rt_safe* combine saved OOF/test predictions of distpfn_t and rt_ot_rot; the decision uses calibration labels only.',
                     'OT views and slope views were computed label-free in Stage 1 (source X and unlabeled cal/test X only).',
                     'All tuned thresholds use calibration labels. acc_05 is reported separately.',
                     'Corruption families are synthetic measurement/dependence changes, not all real-world feature shifts.',
                     'No-shift sampling and finite-source model error can still produce score differences.',
                     'Complete observed panel means all settings represented among loaded caches; consult coverage.csv for planned but absent settings.']),out/'evaluation_manifest.json')
    print('\n'+summary.to_string(index=False))
    print('\nSummary:',out/'summary.csv')
    print('Paired differences:',out/'paired_differences.csv')
    if args.allow_test_double: print('WARNING: TEST-DOUBLE OUTPUTS ARE NOT TABPFN RESULTS.')
    if errors: print(f'{len(errors)} missing/failed caches recorded; do not silently drop failures from paper reporting.')


if __name__=='__main__': main()
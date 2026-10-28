"""
eval_openml_naicl_est.py
------------------------
Stage 2: Load raw TabPFN probs from _naicl_est.pkl and apply METHOD correction.
CPU only — runs in seconds per (beta, seed).

Differences from eval_openml_naicl.py:
  1. mc_suffix = '_naicl_est'  (reads _naicl_est.pkl)
  2. SLURM array is 30 tasks = 6 betas × 5 seeds (no alpha axis).
  3. out_dir = data/results_naicl_est/

SLURM: 30 tasks = 6 betas × 5 seeds
  METHOD=tabpfn        sbatch --array=0-29 run_eval_naicl_est.sh
  METHOD=distpfn_t     sbatch --array=0-29 run_eval_naicl_est.sh
  METHOD=cal_prior     sbatch --array=0-29 run_eval_naicl_est.sh
  METHOD=inverse_prior sbatch --array=0-29 run_eval_naicl_est.sh
"""

import os
import pickle
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score, log_loss, accuracy_score

from .. import BASE_DIR, OPENML_LIST

METHOD = os.environ.get("METHOD", "attpfn")
MC_K   = int(os.environ.get("MC_K", "8"))
print(f"METHOD={METHOD}  MC_K={MC_K}")

betas = [0.0, 0.1, 0.5, 1.0, 2.0, 5.0]
seeds = [2025, 2026, 2027, 2028, 2029]

task_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
beta    = betas[task_id % len(betas)]
SEED    = seeds[task_id // len(betas)]

print(f"Task ID: {task_id} | beta={beta} | SEED={SEED}")

PROBS_DIR = os.path.join(BASE_DIR, 'data/probs')
mc_suffix = '_naicl_est'                                                         # CHANGED
LOAD_PATH = os.path.join(PROBS_DIR, f'probs_beta{beta}_seed{SEED}{mc_suffix}.pkl')  # CHANGED: no alpha

if not os.path.exists(LOAD_PATH):
    raise FileNotFoundError(
        f"Probs file not found: {LOAD_PATH}\n"
        f"Run eval_save_probs_naicl_est.py first.")

with open(LOAD_PATH, 'rb') as f:
    saved = pickle.load(f)
print(f"Loaded {len(saved)} datasets from {LOAD_PATH}")


# ── Helper functions ──────────────────────────────────────────────────────────
def cross_entropy(p, q, eps=1e-12):
    p = np.asarray(p)
    q = np.clip(q, eps, 1.0)
    log_q = np.log(q)
    if p.ndim == 1:
        return -np.sum(p * log_q)
    return -np.sum(p * log_q, axis=1)


def softmax_temperature(p, T=1.0):
    if np.isscalar(T) or (isinstance(T, np.ndarray) and T.ndim == 0):
        p = p / T
    else:
        p = p / T[:, np.newaxis]
    p = p - np.max(p, axis=-1, keepdims=True)
    exp_p = np.exp(p)
    return exp_p / np.sum(exp_p, axis=-1, keepdims=True)


def fit_gmm_1d(x, n_iter=50):
    x = np.asarray(x, dtype=np.float64)
    med = np.median(x)
    mu    = np.array([x[x <= med].mean() if (x <= med).any() else x.min(),
                      x[x >  med].mean() if (x >  med).any() else x.max()])
    sigma = np.array([x[x <= med].std() + 1e-6 if (x <= med).any() else 1.0,
                      x[x >  med].std() + 1e-6 if (x >  med).any() else 1.0])
    pi    = np.array([0.5, 0.5])

    for _ in range(n_iter):
        def gauss(xi, m, s):
            return np.exp(-0.5 * ((xi - m) / s) ** 2) / (s * np.sqrt(2 * np.pi) + 1e-12)
        r0 = pi[0] * gauss(x, mu[0], sigma[0])
        r1 = pi[1] * gauss(x, mu[1], sigma[1])
        denom = r0 + r1 + 1e-12
        r0 /= denom
        r1 /= denom
        for k, r in enumerate([r0, r1]):
            rsum     = r.sum() + 1e-12
            mu[k]    = (r * x).sum() / rsum
            sigma[k] = np.sqrt((r * (x - mu[k]) ** 2).sum() / rsum) + 1e-6
            pi[k]    = rsum / len(x)

    return mu, sigma, pi


def apply_correction(y_prob, y_train_np, attn, method):
    """Apply METHOD correction to raw TabPFN probs. Returns corrected probs."""
    n_classes     = y_prob.shape[1]
    y_prior_train = np.bincount(y_train_np.astype(int), minlength=n_classes) / len(y_train_np)

    if method == "tabpfn":
        return y_prob

    elif method == "distpfn_t":
        P_test_avg = y_prob.mean(axis=0)
        tau        = cross_entropy(P_test_avg, y_prior_train)
        P_test_adj = softmax_temperature(P_test_avg, T=tau)
        adjusted   = (y_prob * P_test_adj) / (y_prior_train + 1e-8)
        return adjusted / adjusted.sum(axis=1, keepdims=True)

    elif method == "distpfn":
        pi_test   = y_prob.mean(axis=0)
        corrected = y_prob * (pi_test / (y_prior_train + 1e-12))[None, :]
        corrected /= corrected.sum(axis=1, keepdims=True)
        return corrected

    elif method == "attpfn":
        p_test_est   = y_prob.mean(axis=0)
        label_factor = p_test_est / (y_prior_train + 1e-12)
        if attn is not None:
            feat_factor = np.zeros((y_prob.shape[0], n_classes))
            for c in range(n_classes):
                mask = (y_train_np == c)
                if mask.sum() > 0:
                    feat_factor[:, c] = attn[:, mask].sum(axis=1) / (y_prior_train[c] + 1e-12)
                else:
                    feat_factor[:, c] = 1.0
        else:
            feat_factor = np.ones_like(y_prob)
        corrected  = y_prob * label_factor[None, :] * feat_factor
        corrected /= corrected.sum(axis=1, keepdims=True) + 1e-12
        return corrected

    elif method == "bbse":
        w = y_prob.mean(axis=0) / (y_prior_train + 1e-12)
        for _ in range(10):
            adjusted   = y_prob * w[None, :]
            adjusted  /= adjusted.sum(axis=1, keepdims=True) + 1e-12
            p_test_est = adjusted.mean(axis=0)
            w          = p_test_est / (y_prior_train + 1e-12)
        corrected  = y_prob * w[None, :]
        corrected /= corrected.sum(axis=1, keepdims=True) + 1e-12
        return corrected

    elif method == "cspe":
        confidence = y_prob.max(axis=1)
        threshold  = np.percentile(confidence, 70)
        mask_conf  = confidence >= threshold
        if mask_conf.sum() >= n_classes:
            pi_test = y_prob[mask_conf].mean(axis=0)
        else:
            pi_test = y_prob.mean(axis=0)
        w          = pi_test / (y_prior_train + 1e-12)
        corrected  = y_prob * w[None, :]
        corrected /= corrected.sum(axis=1, keepdims=True) + 1e-12
        return corrected

    elif method == "reg_prior":
        lam        = 0.3
        pi_uniform = np.ones(n_classes) / n_classes
        pi_test    = y_prob.mean(axis=0)
        pi_reg     = (1 - lam) * pi_test + lam * pi_uniform
        w          = pi_reg / (y_prior_train + 1e-12)
        corrected  = y_prob * w[None, :]
        corrected /= corrected.sum(axis=1, keepdims=True) + 1e-12
        return corrected

    elif method == "inverse_prior":
        corrected = y_prob.astype(np.float64) / (y_prior_train[None, :] + 1e-12)
        corrected /= corrected.sum(axis=1, keepdims=True)
        return corrected

    elif method == "cal_prior":
        log_p = np.log(np.clip(y_prob, 1e-12, 1.0))

        def neg_avg_entropy(T):
            p_cal   = softmax_temperature(log_p, T)
            entropy = -(p_cal * np.log(p_cal + 1e-12)).sum(axis=1)
            return -entropy.mean()

        res        = minimize_scalar(neg_avg_entropy, bounds=(0.5, 20.0), method='bounded')
        T_opt      = float(res.x)
        y_prob_cal = softmax_temperature(log_p, T_opt)
        pi_test    = y_prob_cal.mean(axis=0)
        w          = pi_test / (y_prior_train + 1e-12)
        corrected  = y_prob * w[None, :]
        corrected /= corrected.sum(axis=1, keepdims=True) + 1e-12
        return corrected

    elif method == "cal_prior_fast":
        log_p   = np.log(np.clip(y_prob.astype(np.float64), 1e-12, 1.0))
        pi_test = softmax_temperature(log_p, T=20.0).mean(axis=0)
        corrected = y_prob * (pi_test / (y_prior_train + 1e-12))[None, :]
        corrected /= corrected.sum(axis=1, keepdims=True)
        return corrected

    elif method == "jcpe":
        log_p  = np.log(np.clip(y_prob, 1e-12, 1.0))
        pi_est = y_prob.mean(axis=0)

        for _ in range(5):
            def kl_loss(T):
                p_cal  = softmax_temperature(log_p, T)
                p_mean = p_cal.mean(axis=0)
                return np.sum(pi_est * np.log((pi_est + 1e-12) / (p_mean + 1e-12)))

            res    = minimize_scalar(kl_loss, bounds=(0.1, 20.0), method='bounded')
            T_opt  = float(res.x)
            p_cal  = softmax_temperature(log_p, T_opt)
            pi_est = p_cal.mean(axis=0)

        w          = pi_est / (y_prior_train + 1e-12)
        corrected  = y_prob * w[None, :]
        corrected /= corrected.sum(axis=1, keepdims=True) + 1e-12
        return corrected

    elif method == "adapt_prior":
        log_p   = np.log(np.clip(y_prob, 1e-12, 1.0))
        entropy = -(y_prob * log_p).sum(axis=1)

        if len(entropy) < 10 or entropy.std() < 1e-6:
            return apply_correction(y_prob, y_train_np, attn, "cal_prior")

        mu, sigma, pi_mix = fit_gmm_1d(entropy)
        if mu[0] > mu[1]:
            mu, sigma, pi_mix = mu[::-1], sigma[::-1], pi_mix[::-1]

        def gauss(x, m, s):
            return np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi) + 1e-12)

        p_noisy    = pi_mix[1] * gauss(entropy, mu[1], sigma[1])
        p_clean    = pi_mix[0] * gauss(entropy, mu[0], sigma[0])
        prob_noisy = p_noisy / (p_noisy + p_clean + 1e-12)

        gamma = float(os.environ.get("ADAPT_GAMMA", "10.0"))
        T_i   = 1.0 + gamma * prob_noisy

        log_p_scaled = log_p / T_i[:, None]
        log_p_scaled = log_p_scaled - log_p_scaled.max(axis=1, keepdims=True)
        exp_p        = np.exp(log_p_scaled)
        y_prob_cal   = exp_p / exp_p.sum(axis=1, keepdims=True)

        pi_test    = y_prob_cal.mean(axis=0)
        w          = pi_test / (y_prior_train + 1e-12)
        corrected  = y_prob * w[None, :]
        corrected /= corrected.sum(axis=1, keepdims=True) + 1e-12
        return corrected

    elif method == "flow_prior":
        p = np.clip(y_prob.astype(np.float64), 1e-12, 1.0)

        def kl_train(eps):
            p_sharp = p ** (1.0 + eps)
            p_sharp /= p_sharp.sum(axis=1, keepdims=True) + 1e-12
            p_mean   = p_sharp.mean(axis=0)
            return np.sum(
                y_prior_train * np.log(
                    (y_prior_train + 1e-12) / (p_mean + 1e-12)
                )
            )

        res = minimize_scalar(kl_train, bounds=(0.0, 10.0), method='bounded')
        eps = float(res.x)

        p_sharp = p ** (1.0 + eps)
        p_sharp /= p_sharp.sum(axis=1, keepdims=True) + 1e-12

        log_p_sharp = np.log(np.clip(p_sharp, 1e-12, 1.0))

        def neg_avg_entropy(T):
            p_cal   = softmax_temperature(log_p_sharp, T)
            entropy = -(p_cal * np.log(p_cal + 1e-12)).sum(axis=1)
            return -entropy.mean()

        res2  = minimize_scalar(neg_avg_entropy, bounds=(0.5, 20.0), method='bounded')
        T_opt = float(res2.x)
        p_cal = softmax_temperature(log_p_sharp, T_opt)

        pi_test   = p_cal.mean(axis=0)
        w         = pi_test / (y_prior_train + 1e-12)
        corrected = y_prob * w[None, :]
        corrected /= corrected.sum(axis=1, keepdims=True) + 1e-12
        return corrected

    elif method == "mlls_ts":
        p     = np.clip(y_prob.astype(np.float64), 1e-12, 1.0)
        log_p = np.log(p)

        def neg_avg_entropy(T):
            p_cal   = softmax_temperature(log_p, T)
            entropy = -(p_cal * np.log(p_cal + 1e-12)).sum(axis=1)
            return -entropy.mean()

        res   = minimize_scalar(neg_avg_entropy, bounds=(0.5, 20.0), method='bounded')
        T_opt = float(res.x)
        p_cal = softmax_temperature(log_p, T_opt)

        pi_test = p_cal.mean(axis=0)
        pi_test /= pi_test.sum()

        for _ in range(200):
            pi_test_old = pi_test.copy()
            w = pi_test / (y_prior_train + 1e-12)
            q = p_cal * w[None, :]
            q /= q.sum(axis=1, keepdims=True) + 1e-12
            pi_test = q.mean(axis=0)
            pi_test /= pi_test.sum()
            if np.max(np.abs(pi_test - pi_test_old)) < 1e-7:
                break

        w_final   = pi_test / (y_prior_train + 1e-12)
        corrected = y_prob * w_final[None, :]
        corrected /= corrected.sum(axis=1, keepdims=True) + 1e-12
        return corrected

    elif method == "em_dirichlet":
        p     = np.clip(y_prob.astype(np.float64), 1e-12, 1.0)
        log_p = np.log(p)

        def neg_avg_entropy(T):
            p_cal   = softmax_temperature(log_p, T)
            entropy = -(p_cal * np.log(p_cal + 1e-12)).sum(axis=1)
            return -entropy.mean()

        res   = minimize_scalar(neg_avg_entropy, bounds=(0.5, 20.0), method='bounded')
        T_opt = float(res.x)
        p_cal = softmax_temperature(log_p, T_opt)

        n, C = p_cal.shape
        alpha_dir = float(np.sqrt(n)) * y_prior_train

        pi_test = p_cal.mean(axis=0)
        pi_test /= pi_test.sum()

        for _ in range(200):
            pi_test_old = pi_test.copy()
            w = pi_test / (y_prior_train + 1e-12)
            q = p_cal * w[None, :]
            q /= q.sum(axis=1, keepdims=True) + 1e-12
            counts  = q.sum(axis=0)
            pi_test = counts + alpha_dir - 1.0
            pi_test = np.maximum(pi_test, 1e-12)
            pi_test /= pi_test.sum()
            if np.max(np.abs(pi_test - pi_test_old)) < 1e-7:
                break

        w_final   = pi_test / (y_prior_train + 1e-12)
        corrected = y_prob * w_final[None, :]
        corrected /= corrected.sum(axis=1, keepdims=True) + 1e-12
        return corrected

    elif method == "renyi_prior":
        p     = np.clip(y_prob.astype(np.float64), 1e-12, 1.0)
        log_p = np.log(p)

        def neg_avg_entropy(T):
            p_cal   = softmax_temperature(log_p, T)
            entropy = -(p_cal * np.log(p_cal + 1e-12)).sum(axis=1)
            return -entropy.mean()

        res   = minimize_scalar(neg_avg_entropy, bounds=(0.5, 20.0), method='bounded')
        T_opt = float(res.x)
        p_cal = softmax_temperature(log_p, T_opt)

        pi_test = p_cal.mean(axis=0)
        pi_test /= pi_test.sum()

        for _ in range(200):
            pi_test_old = pi_test.copy()
            w = pi_test / (y_prior_train + 1e-12)
            q = p_cal * w[None, :]
            q /= q.sum(axis=1, keepdims=True) + 1e-12
            pi_em = q.mean(axis=0)
            pi_em = np.maximum(pi_em, 1e-12)
            pi_em /= pi_em.sum()
            pi_renyi = pi_em * np.sqrt(pi_em / (y_prior_train + 1e-12))
            pi_renyi = np.maximum(pi_renyi, 1e-12)
            pi_renyi /= pi_renyi.sum()
            pi_test = 0.7 * pi_em + 0.3 * pi_renyi
            pi_test /= pi_test.sum()
            if np.max(np.abs(pi_test - pi_test_old)) < 1e-7:
                break

        w_final   = pi_test / (y_prior_train + 1e-12)
        corrected = y_prob * w_final[None, :]
        corrected /= corrected.sum(axis=1, keepdims=True) + 1e-12
        return corrected

    elif method == "mlls_ensemble":
        p     = np.clip(y_prob.astype(np.float64), 1e-12, 1.0)
        log_p = np.log(p)

        all_corrected = []
        T_candidates  = [0.5, 1.0, 2.0, 5.0, 10.0]

        for T_init in T_candidates:
            p_cal = softmax_temperature(log_p, T_init)
            pi_test = p_cal.mean(axis=0)
            pi_test /= pi_test.sum()

            for _ in range(200):
                pi_old = pi_test.copy()
                w      = pi_test / (y_prior_train + 1e-12)
                q      = p_cal * w[None, :]
                q     /= q.sum(axis=1, keepdims=True) + 1e-12
                pi_test = q.mean(axis=0)
                pi_test /= pi_test.sum()
                if np.max(np.abs(pi_test - pi_old)) < 1e-7:
                    break

            w_final = pi_test / (y_prior_train + 1e-12)
            corr    = y_prob * w_final[None, :]
            corr   /= corr.sum(axis=1, keepdims=True) + 1e-12
            all_corrected.append(corr)

        log_ensemble = np.mean([np.log(c + 1e-12) for c in all_corrected], axis=0)
        corrected    = np.exp(log_ensemble)
        corrected   /= corrected.sum(axis=1, keepdims=True) + 1e-12
        return corrected

    else:
        raise ValueError(f"Unknown METHOD: {method!r}.")


# ── Main ──────────────────────────────────────────────────────────────────────
scores = {}

for name, data in saved.items():
    y_prob     = data['y_prob'].copy()
    attn       = data['attn']
    y_train_np = data['y_train_np']
    y_test_np  = data['y_test_np']
    n_classes  = data['n_classes']

    y_prob = apply_correction(y_prob, y_train_np, attn, METHOD)
    y_pred = y_prob.argmax(axis=1)
    y_eval = y_prob[:, 1] if n_classes == 2 else y_prob

    scores[name] = {
        'roc':           roc_auc_score(y_test_np, y_eval, multi_class="ovr"),
        'accuracy':      accuracy_score(y_test_np, y_pred),
        'cross_entropy': log_loss(y_test_np, y_eval),
    }

# ── Save CSV ──────────────────────────────────────────────────────────────────
openml_list = OPENML_LIST
scores_df   = pd.DataFrame(scores).T.reset_index()
scores_df.columns = ['Name', 'roc', 'accuracy', 'cross_entropy']
result_df   = pd.merge(openml_list.reset_index(), scores_df, on='Name')

out_dir  = os.path.join(BASE_DIR, 'data/results_naicl_est')                     # CHANGED
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, f'openml_{METHOD}_beta{beta}_seed{SEED}.csv')  # CHANGED: no alpha
result_df.to_csv(out_path, index=False)
print(f"Saved → {out_path}")

roc_vals = [s['roc'] for s in scores.values()]
acc_vals = [s['accuracy'] for s in scores.values()]
print(f"Datasets: {len(scores)}")
print(f"Mean ROC: {sum(roc_vals)/len(roc_vals):.3f}")
print(f"Mean Acc: {sum(acc_vals)/len(acc_vals):.3f}")

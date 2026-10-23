"""
eval_openml.py
--------------
Stage 2: Load raw TabPFN probs from .pkl and apply METHOD correction.
CPU only — runs in seconds per (beta, alpha, seed).

SLURM: 90 tasks = 6 betas × 3 alphas × 5 seeds
  METHOD=tabpfn     sbatch --array=0-89 run_eval.sh
  METHOD=distpfn_t  sbatch --array=0-89 run_eval.sh
  METHOD=attpfn     sbatch --array=0-89 run_eval.sh
  METHOD=bbse       sbatch --array=0-89 run_eval.sh
  METHOD=cspe       sbatch --array=0-89 run_eval.sh
  METHOD=reg_prior  sbatch --array=0-89 run_eval.sh
  METHOD=cal_prior  sbatch --array=0-89 run_eval.sh
  METHOD=jcpe       sbatch --array=0-89 run_eval.sh

Run eval_save_probs.py first to generate the .pkl files.
"""

import os
import pickle
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score, log_loss, accuracy_score

# ── adjust these imports to match your project layout ──────────────────────────
from .. import BASE_DIR, OPENML_LIST
# ──────────────────────────────────────────────────────────────────────────────

METHOD = os.environ.get("METHOD", "attpfn")
print(f"METHOD={METHOD}")

# ── Shift grid (must match eval_save_probs.py exactly) ───────────────────────
betas  = [0.0, 0.1, 0.5, 1.0, 2.0, 5.0]
alphas = [0.0, 1.0, 2.0]
seeds  = [2025, 2026, 2027, 2028, 2029]

task_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
beta    = betas[task_id % len(betas)]
ALPHA   = alphas[(task_id // len(betas)) % len(alphas)]
SEED    = seeds[task_id // (len(betas) * len(alphas))]

print(f"Task ID: {task_id} | beta={beta} | alpha={ALPHA} | SEED={SEED}")

# ── Load saved probs ──────────────────────────────────────────────────────────
PROBS_DIR = os.path.join(BASE_DIR, 'data/probs')
LOAD_PATH = os.path.join(PROBS_DIR, f'probs_beta{beta}_alpha{ALPHA}_seed{SEED}.pkl')

if not os.path.exists(LOAD_PATH):
    raise FileNotFoundError(
        f"Probs file not found: {LOAD_PATH}\n"
        "Run eval_save_probs.py first.")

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
# ─────────────────────────────────────────────────────────────────────────────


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

    elif method == "jcpe":
        # ── Joint Calibration and Prior Estimation ────────────────────────────
        # cal_prior finds T then estimates π_test separately — two decoupled steps.
        # JCPE jointly optimizes T and π_test via alternating minimization:
        #   E-step: given T, estimate π_test = mean(softmax(log_p / T))
        #   M-step: given π_test, find T that minimizes KL(π_test || mean(softmax(log_p / T)))
        # This finds the (T, π_test) pair that are mutually consistent —
        # neither overfit to the other — and converges in ~5 iterations.
        log_p  = np.log(np.clip(y_prob, 1e-12, 1.0))
        pi_est = y_prob.mean(axis=0)  # initialize with raw mean

        for _ in range(5):
            # M-step: find T that makes calibrated mean match current pi_est
            def kl_loss(T):
                p_cal  = softmax_temperature(log_p, T)
                p_mean = p_cal.mean(axis=0)
                return np.sum(pi_est * np.log((pi_est + 1e-12) / (p_mean + 1e-12)))

            res   = minimize_scalar(kl_loss, bounds=(0.1, 20.0), method='bounded')
            T_opt = float(res.x)

            # E-step: update pi_est from calibrated probs at new T
            p_cal  = softmax_temperature(log_p, T_opt)
            pi_est = p_cal.mean(axis=0)

        # Apply prior correction to original probs using jointly estimated prior
        w          = pi_est / (y_prior_train + 1e-12)
        corrected  = y_prob * w[None, :]
        corrected /= corrected.sum(axis=1, keepdims=True) + 1e-12
        return corrected
        # ─────────────────────────────────────────────────────────────────────

    else:
        raise ValueError(
            f"Unknown METHOD: {method!r}. "
            "Choose: tabpfn | distpfn_t | attpfn | bbse | cspe | reg_prior | cal_prior | jcpe")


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

out_dir  = os.path.join(BASE_DIR, 'data')
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, f'openml_{METHOD}_beta{beta}_alpha{ALPHA}_seed{SEED}.csv')
result_df.to_csv(out_path, index=False)
print(f"Saved → {out_path}")

roc_vals = [s['roc'] for s in scores.values()]
acc_vals = [s['accuracy'] for s in scores.values()]
print(f"Datasets: {len(scores)}")
print(f"Mean ROC: {sum(roc_vals)/len(roc_vals):.3f}")
print(f"Mean Acc: {sum(acc_vals)/len(acc_vals):.3f}")
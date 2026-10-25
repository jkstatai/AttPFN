"""
eval_openml.py
--------------
Stage 2: Load raw TabPFN probs from .pkl and apply METHOD correctionnn.
CPU only — runs in seconds per (beta, alpha, seed).

SLURM: 90 tasks = 6 betas × 3 alphas × 5 seeds
  METHOD=tabpfn          sbatch --array=0-89 run_eval.sh
  METHOD=distpfn_t       sbatch --array=0-89 run_eval.sh
  METHOD=distpfn         sbatch --array=0-89 run_eval.sh
  METHOD=attpfn          sbatch --array=0-89 run_eval.sh
  METHOD=bbse            sbatch --array=0-89 run_eval.sh
  METHOD=cspe            sbatch --array=0-89 run_eval.sh
  METHOD=reg_prior       sbatch --array=0-89 run_eval.sh
  METHOD=cal_prior       sbatch --array=0-89 run_eval.sh
  METHOD=cal_prior_fast  sbatch --array=0-89 run_eval.sh
  METHOD=inverse_prior   sbatch --array=0-89 run_eval.sh
  METHOD=jcpe            sbatch --array=0-89 run_eval.sh
  METHOD=adapt_prior     sbatch --array=0-89 run_eval.sh
  METHOD=flow_prior      sbatch --array=0-89 run_eval.sh
  METHOD=rad             sbatch --array=0-89 run_eval.sh
  METHOD=rad_single      sbatch --array=0-89 run_eval.sh
  METHOD=rad_shuffled    sbatch --array=0-89 run_eval.sh
  METHOD=mlls_ts         sbatch --array=0-89 run_eval.sh
  METHOD=em_dirichlet    sbatch --array=0-89 run_eval.sh
  METHOD=renyi_prior     sbatch --array=0-89 run_eval.sh
  METHOD=mlls_ensemble   sbatch --array=0-89 run_eval.sh

Run eval_save_probs.py first to generate the .pkl files.
"""

import os
import pickle
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score, log_loss, accuracy_score

from .. import BASE_DIR, OPENML_LIST

METHOD = os.environ.get("METHOD", "attpfn")
print(f"METHOD={METHOD}")

betas  = [0.0, 0.1, 0.5, 1.0, 2.0, 5.0]
alphas = [0.0, 1.0, 2.0]
seeds  = [2025, 2026, 2027, 2028, 2029]

task_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
beta    = betas[task_id % len(betas)]
ALPHA   = alphas[(task_id // len(betas)) % len(alphas)]
SEED    = seeds[task_id // (len(betas) * len(alphas))]

print(f"Task ID: {task_id} | beta={beta} | alpha={ALPHA} | SEED={SEED}")

PROBS_DIR = os.path.join(BASE_DIR, 'data/probs')

# Current (line 56):
#LOAD_PATH = os.path.join(PROBS_DIR, f'probs_beta{beta}_alpha{ALPHA}_seed{SEED}.pkl')

# Change to:
LOAD_PATH = os.path.join(PROBS_DIR, f'probs_beta{beta}_alpha{ALPHA}_seed{SEED}_mc8.pkl')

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


def fit_gmm_1d(x, n_iter=50):
    """Fit a 2-component 1D Gaussian mixture via EM."""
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
        # ── Gradient-Flow Feature-Shift Denoising + Prior Correction ─────────
        #
        # Motivation:
        #   Gaussian feature noise pushes TabPFN predictions toward the
        #   simplex center — it inflates entropy. This is not uniform
        #   miscalibration (which temperature scaling fixes globally);
        #   it is a structured distortion of the probability simplex.
        #
        # Model:
        #   Under small isotropic Gaussian noise on x, the noisy prediction
        #   p_noisy is related to the clean prediction p_clean by a
        #   gradient flow on the simplex driven by the Fisher score:
        #
        #     p_noisy ≈ p_clean + δ · ∇_p H(p_clean)
        #
        #   where H is Shannon entropy and δ ∝ α² (noise variance).
        #   Inverting this flow to first order gives:
        #
        #     p_clean ≈ p_noisy - δ · ∇_p H(p_noisy)
        #             ∝ p_noisy^(1 + ε)     [Tsallis sharpening]
        #
        #   because ∇_p H(p) = -(1 + log p), so subtracting it from
        #   log p_noisy gives (1+ε)·log p_noisy up to a constant.
        #
        # Self-supervised ε selection:
        #   Under zero label shift, the sharpened mean should match
        #   π_train. We find ε* by minimizing:
        #
        #     KL(π_train || mean(sharpen(y_prob, ε)))
        #
        #   This uses only y_prob and y_prior_train — no labels needed.
        #   When label shift is also present, ε* undershoots (good: it
        #   only partially corrects feature shift, leaving label shift
        #   correction to the subsequent cal_prior step).
        #
        # Pipeline:
        #   1. Tsallis-sharpen y_prob with ε* → undo feature-shift inflation
        #   2. Run cal_prior entropy maximization on sharpened probs
        #      → estimate π_test (handles label shift)
        #   3. Apply prior correction to ORIGINAL y_prob
        #      → final corrected predictions
        # ─────────────────────────────────────────────────────────────────────

        p = np.clip(y_prob.astype(np.float64), 1e-12, 1.0)

        # Step 1: find ε* via self-supervised KL minimization
        def kl_train(eps):
            p_sharp = p ** (1.0 + eps)
            p_sharp /= p_sharp.sum(axis=1, keepdims=True) + 1e-12
            p_mean   = p_sharp.mean(axis=0)
            # KL(π_train || p_mean)
            return np.sum(
                y_prior_train * np.log(
                    (y_prior_train + 1e-12) / (p_mean + 1e-12)
                )
            )

        res = minimize_scalar(kl_train, bounds=(0.0, 10.0), method='bounded')
        eps = float(res.x)

        # Step 2: Tsallis sharpen — invert the entropy-inflating flow
        p_sharp = p ** (1.0 + eps)
        p_sharp /= p_sharp.sum(axis=1, keepdims=True) + 1e-12

        # Step 3: cal_prior entropy maximization on sharpened probs
        # → estimates π_test under label shift
        log_p_sharp = np.log(np.clip(p_sharp, 1e-12, 1.0))

        def neg_avg_entropy(T):
            p_cal   = softmax_temperature(log_p_sharp, T)
            entropy = -(p_cal * np.log(p_cal + 1e-12)).sum(axis=1)
            return -entropy.mean()

        res2  = minimize_scalar(neg_avg_entropy, bounds=(0.5, 20.0), method='bounded')
        T_opt = float(res2.x)
        p_cal = softmax_temperature(log_p_sharp, T_opt)

        # Step 4: estimate π_test and correct ORIGINAL probs
        pi_test   = p_cal.mean(axis=0)
        w         = pi_test / (y_prior_train + 1e-12)
        corrected = y_prob * w[None, :]
        corrected /= corrected.sum(axis=1, keepdims=True) + 1e-12
        return corrected
        # ─────────────────────────────────────────────────────────────────────

    elif method in ("rad", "rad_single", "rad_shuffled"):
        from scipy import sparse
        from sklearn.neighbors import NearestNeighbors

        strength       = float(os.environ.get("RAD_STRENGTH", "0.5"))
        k              = int(os.environ.get("RAD_K", "15"))
        projection_dim = int(os.environ.get("RAD_PROJECTION", "64"))
        geometry_tol   = 1e-7

        if not np.isfinite(strength) or strength < 0:
            raise ValueError("RAD_STRENGTH must be finite and nonneg.")
        if k < 1 or projection_dim < 1:
            raise ValueError("RAD_K and RAD_PROJECTION must be positive.")

        p      = np.asarray(y_prob, dtype=np.float64)
        labels = np.asarray(y_train_np)

        if p.ndim != 2 or len(p) == 0 or p.shape[1] < 2:
            raise ValueError("RAD requires nonempty (n_test, n_classes>=2) probs.")
        if not np.all(np.isfinite(p)) or np.any(p < 0) or np.any(p > 1):
            raise ValueError("Invalid cached probabilities.")
        if not np.allclose(p.sum(axis=1), 1.0, atol=1e-6, rtol=0):
            raise ValueError("Cached probability rows must sum to one.")
        if (labels.ndim != 1 or labels.size == 0
                or not np.all(np.isfinite(labels))
                or np.any(labels != np.floor(labels))):
            raise ValueError("Training labels must be a nonempty integer vector.")

        labels = labels.astype(np.int64)

        if np.any(labels < 0) or np.any(labels >= n_classes):
            raise ValueError("Labels must be 0,...,C-1 in probability-column order.")
        if np.any(np.bincount(labels, minlength=n_classes) == 0):
            raise ValueError("Every probability column needs a represented source class.")

        p = p / p.sum(axis=1, keepdims=True)

        base = apply_correction(p, labels, None, "cal_prior")
        base = np.asarray(base, dtype=np.float64)
        base /= base.sum(axis=1, keepdims=True)

        def fallback(reason):
            print(f"  {method}: cal_prior fallback ({reason})")
            return base.copy()

        if attn is None:
            return fallback("missing attention")

        A = np.asarray(attn, dtype=np.float64)

        if A.shape != (len(p), len(labels)):
            raise ValueError("Attention must have shape (n_test, n_train).")
        if not np.all(np.isfinite(A)) or np.any(A < 0):
            raise ValueError("Attention must be finite and nonneg.")

        row_mass = A.sum(axis=1, keepdims=True)
        if not np.all(np.isfinite(row_mass)) or np.any(row_mass <= 0):
            raise ValueError("Every attention row must have positive finite mass.")

        A = A / row_mass

        if strength == 0 or len(p) < 2:
            return fallback("zero strength or fewer than two test observations")
        if len(p) > 5000:
            raise ValueError("This graph implementation supports at most 5000 test rows.")

        child_seeds = np.random.SeedSequence(int(SEED)).spawn(4)
        blocks      = [np.flatnonzero(labels == c) for c in range(n_classes)]

        if method == "rad_shuffled":
            rng_shuffle = np.random.default_rng(child_seeds[1])
            A = A.copy()
            for columns in blocks:
                for i in range(len(A)):
                    A[i, columns] = rng_shuffle.permutation(A[i, columns])

        if method == "rad_single":
            views = [[columns for columns in blocks if len(columns) >= 2]]
        else:
            rng_split = np.random.default_rng(child_seeds[0])
            left, right = [], []
            for columns in blocks:
                if len(columns) >= 4:
                    shuffled = rng_split.permutation(columns)
                    left.append(shuffled[::2])
                    right.append(shuffled[1::2])
            views = [left, right]

        if not views[0]:
            return fallback("too few source observations per class")

        def build_graph(column_blocks, rng):
            features = []
            for columns in column_blocks:
                block  = A[:, columns]
                mass   = block.sum(axis=1, keepdims=True)
                active = mass[:, 0] > 0

                conditional = np.full(block.shape, 1.0 / len(columns))
                np.divide(block, mass, out=conditional, where=mass > 0)
                conditional = 0.95 * conditional + 0.05 / len(columns)

                root     = np.sqrt(conditional)
                residual = root - root.mean(axis=0, keepdims=True)
                residual[~active] = 0.0
                features.append(residual)

            R     = np.concatenate(features, axis=1) / np.sqrt(len(features))
            empty = sparse.csr_matrix((len(p), len(p)), dtype=np.float64)

            if np.linalg.norm(R, axis=1).max() <= geometry_tol:
                return empty

            if R.shape[1] > projection_dim:
                projection = rng.normal(size=(R.shape[1], projection_dim))
                R = R @ (projection / np.sqrt(projection_dim))

            norms       = np.linalg.norm(R, axis=1)
            active_rows = np.flatnonzero(norms > geometry_tol)

            if len(active_rows) < 2:
                return empty

            Z         = R[active_rows] / norms[active_rows, None]
            neighbors = NearestNeighbors(
                n_neighbors=min(k + 1, len(active_rows)),
                metric="cosine", algorithm="brute", n_jobs=1,
            ).fit(Z)
            distances, indices = neighbors.kneighbors(Z)

            rows_out, cols_out, weights = [], [], []
            for local_i, global_i in enumerate(active_rows):
                accepted = 0
                for distance, local_j in zip(distances[local_i], indices[local_i]):
                    if local_i == local_j:
                        continue
                    similarity = float(np.clip(1.0 - distance, 0.0, 1.0))
                    if similarity <= 0:
                        continue
                    rows_out.append(int(global_i))
                    cols_out.append(int(active_rows[local_j]))
                    weights.append(similarity ** 2)
                    accepted += 1
                    if accepted == k:
                        break

            directed = sparse.csr_matrix(
                (weights, (rows_out, cols_out)), shape=(len(p), len(p))
            )
            graph = directed.minimum(directed.T).tocsr()
            graph.setdiag(0.0)
            graph.eliminate_zeros()
            return ((graph + graph.T) * 0.5).tocsr()

        graphs = [
            build_graph(view, np.random.default_rng(child_seeds[2 + j]))
            for j, view in enumerate(views)
        ]

        W = graphs[0]
        if len(graphs) == 2:
            W = graphs[0].multiply(graphs[1]).tocsr()
            W.data = np.sqrt(W.data)
            W.eliminate_zeros()

        degree = np.asarray(W.sum(axis=1)).ravel()
        dmax   = float(degree.max())

        if dmax <= 0:
            return fallback("no usable attention-neighbor edges")

        transition = (
            W / dmax + sparse.diags(1.0 - degree / dmax)
        ).tocsr()

        corrected = base.copy()
        converged = False
        for iteration in range(100):
            updated = (base + strength * (transition @ corrected)) / (1.0 + strength)
            change  = np.max(np.abs(updated - corrected))
            corrected = updated
            if change <= 1e-10:
                converged = True
                break

        changed  = np.mean(corrected.argmax(axis=1) != base.argmax(axis=1))
        coverage = np.mean(degree > 0)
        print(
            f"  {method}: edges={W.nnz // 2}, coverage={coverage:.3f}, "
            f"label_changes={changed:.3f}, iterations={iteration + 1}, "
            f"converged={converged}"
        )
        return corrected

    elif method == "mlls_ts":
        # ── Maximum Likelihood Label Shift + Temperature Scaling ──────────────
        #
        # Alexandari et al., NeurIPS 2020:
        # "Maximum Likelihood with Bias-Corrected Calibration is Hard-To-Beat
        #  at Label Shift Adaptation"
        #
        # The provably optimal (MLE) solution for label shift correction.
        # Unlike cal_prior which estimates π_test in one shot, MLLS-TS runs
        # Saerens EM to convergence — finding the self-consistent prior where
        # the reweighted posterior marginal equals the estimated prior.
        #
        # Algorithm:
        #   1. Temperature-scale y_prob (T found via entropy maximization,
        #      same as cal_prior) to correct miscalibration first.
        #   2. Initialize π_test = mean(p_cal)
        #   3. EM loop until convergence:
        #      E-step: q(y=k|i) ∝ p_cal(y=k|i) · [π_test(k) / π_train(k)]
        #              then normalize each row to sum to 1
        #      M-step: π_test(k) = (1/n) Σᵢ q(y=k|i)
        #   4. Apply importance weights w = π_test / π_train to ORIGINAL probs
        #
        # Key difference vs cal_prior: EM iterates until the prior estimate is
        # self-consistent with the corrected posteriors (true MLE). Under strong
        # label shift (high beta), this gap between one-shot and iterative
        # estimation can be substantial.
        # ─────────────────────────────────────────────────────────────────────

        p     = np.clip(y_prob.astype(np.float64), 1e-12, 1.0)
        log_p = np.log(p)

        # Step 1: temperature scaling via entropy maximization
        def neg_avg_entropy(T):
            p_cal   = softmax_temperature(log_p, T)
            entropy = -(p_cal * np.log(p_cal + 1e-12)).sum(axis=1)
            return -entropy.mean()

        res   = minimize_scalar(neg_avg_entropy, bounds=(0.5, 20.0), method='bounded')
        T_opt = float(res.x)
        p_cal = softmax_temperature(log_p, T_opt)  # (N, C)

        # Step 2: Saerens EM to convergence
        pi_test = p_cal.mean(axis=0)   # initialize with calibrated marginal
        pi_test /= pi_test.sum()

        for _ in range(200):
            pi_test_old = pi_test.copy()

            # E-step: reweight by π_test / π_train, normalize rows
            w = pi_test / (y_prior_train + 1e-12)   # (C,)
            q = p_cal * w[None, :]                   # (N, C)
            q /= q.sum(axis=1, keepdims=True) + 1e-12

            # M-step: update π_test
            pi_test = q.mean(axis=0)
            pi_test /= pi_test.sum()

            if np.max(np.abs(pi_test - pi_test_old)) < 1e-7:
                break

        # Step 3: apply importance weights to ORIGINAL (uncalibrated) probs
        w_final   = pi_test / (y_prior_train + 1e-12)
        corrected = y_prob * w_final[None, :]
        corrected /= corrected.sum(axis=1, keepdims=True) + 1e-12
        return corrected

    elif method == "em_dirichlet":
        # ── EM with Dirichlet MAP Prior (FMAPLS, 2025) ───────────────────────
        #
        # "Full MAP Label Shift" — extends Saerens EM with a Dirichlet(α)
        # hyperprior over class priors. Prevents degenerate estimates when
        # some classes are rare under inv_freq label shift.
        #
        # The MAP M-step replaces the standard mean with:
        #   π_test(k) ∝ [Σᵢ q(y=k|i)] + (α_k - 1)
        #
        # where α = s · π_train is the Dirichlet concentration (s = √n).
        # This shrinks π_test toward π_train proportionally, stabilizing
        # estimates for under-represented classes.
        #
        # Algorithm:
        #   1. Temperature-scale y_prob (entropy maximization)
        #   2. Initialize π_test = mean(p_cal)
        #   3. MAP-EM loop until convergence:
        #      E-step: q(y=k|i) ∝ p_cal(y=k|i) · [π_test(k) / π_train(k)]
        #      MAP M-step: π_test(k) ∝ counts(k) + α_k - 1, clipped > 0
        #   4. Apply w = π_test / π_train to ORIGINAL probs
        # ─────────────────────────────────────────────────────────────────────

        p     = np.clip(y_prob.astype(np.float64), 1e-12, 1.0)
        log_p = np.log(p)

        # Step 1: temperature scaling
        def neg_avg_entropy(T):
            p_cal   = softmax_temperature(log_p, T)
            entropy = -(p_cal * np.log(p_cal + 1e-12)).sum(axis=1)
            return -entropy.mean()

        res   = minimize_scalar(neg_avg_entropy, bounds=(0.5, 20.0), method='bounded')
        T_opt = float(res.x)
        p_cal = softmax_temperature(log_p, T_opt)

        n, C = p_cal.shape

        # Dirichlet concentration: α = √n · π_train  (shrinks toward source prior)
        alpha_dir = float(np.sqrt(n)) * y_prior_train   # (C,)

        # Step 2: initialize
        pi_test = p_cal.mean(axis=0)
        pi_test /= pi_test.sum()

        for _ in range(200):
            pi_test_old = pi_test.copy()

            # E-step
            w = pi_test / (y_prior_train + 1e-12)
            q = p_cal * w[None, :]
            q /= q.sum(axis=1, keepdims=True) + 1e-12

            # MAP M-step: expected counts + Dirichlet pseudo-counts
            counts  = q.sum(axis=0)               # (C,) expected counts
            pi_test = counts + alpha_dir - 1.0    # MAP update (α-1 pseudo-obs)
            pi_test = np.maximum(pi_test, 1e-12)  # enforce positivity
            pi_test /= pi_test.sum()

            if np.max(np.abs(pi_test - pi_test_old)) < 1e-7:
                break

        # Step 3: correct original probs
        w_final   = pi_test / (y_prior_train + 1e-12)
        corrected = y_prob * w_final[None, :]
        corrected /= corrected.sum(axis=1, keepdims=True) + 1e-12
        return corrected

    elif method == "renyi_prior":
        # ── Rényi-2 Divergence Prior Estimation ──────────────────────────────
        #
        # Standard EM minimizes KL(π_test || p̄_cal) (reverse KL — mode-seeking).
        # Rényi-2 divergence D₂(p || q) = log Σ p²/q is moment-matched by:
        #   π*(k) ∝ E[p(y=k|x)²] / π_train(k)
        # which upweights classes where the model is consistently confident,
        # and is more robust than KL to low-probability tails.
        #
        # Algorithm:
        #   1. Temperature-scale y_prob (entropy maximization)
        #   2. Initialize π_test = mean(p_cal)
        #   3. EM loop with Rényi-augmented M-step:
        #      E-step: q ∝ p_cal · (π_test / π_train), normalize rows
        #      M-step (standard): π_em = mean(q)
        #      Rényi correction: π_r ∝ π_em · √(π_em / π_train)
        #      Mix: π_test = 0.7·π_em + 0.3·π_r  (convex stability)
        #   4. Apply w = π_test / π_train to ORIGINAL probs
        #
        # The Rényi step sharpens the estimate toward classes where the
        # model's squared-mean confidence exceeds the training frequency —
        # useful under covariate shift that systematically deflates confidence.
        # ─────────────────────────────────────────────────────────────────────

        p     = np.clip(y_prob.astype(np.float64), 1e-12, 1.0)
        log_p = np.log(p)

        # Step 1: temperature scaling
        def neg_avg_entropy(T):
            p_cal   = softmax_temperature(log_p, T)
            entropy = -(p_cal * np.log(p_cal + 1e-12)).sum(axis=1)
            return -entropy.mean()

        res   = minimize_scalar(neg_avg_entropy, bounds=(0.5, 20.0), method='bounded')
        T_opt = float(res.x)
        p_cal = softmax_temperature(log_p, T_opt)

        # Step 2: initialize
        pi_test = p_cal.mean(axis=0)
        pi_test /= pi_test.sum()

        for _ in range(200):
            pi_test_old = pi_test.copy()

            # E-step
            w = pi_test / (y_prior_train + 1e-12)
            q = p_cal * w[None, :]
            q /= q.sum(axis=1, keepdims=True) + 1e-12

            # Standard M-step
            pi_em = q.mean(axis=0)
            pi_em = np.maximum(pi_em, 1e-12)
            pi_em /= pi_em.sum()

            # Rényi-2 correction: upweight by √(π_em / π_train)
            pi_renyi = pi_em * np.sqrt(pi_em / (y_prior_train + 1e-12))
            pi_renyi = np.maximum(pi_renyi, 1e-12)
            pi_renyi /= pi_renyi.sum()

            # Convex mix for stability
            pi_test = 0.7 * pi_em + 0.3 * pi_renyi
            pi_test /= pi_test.sum()

            if np.max(np.abs(pi_test - pi_test_old)) < 1e-7:
                break

        # Step 3: correct original probs
        w_final   = pi_test / (y_prior_train + 1e-12)
        corrected = y_prob * w_final[None, :]
        corrected /= corrected.sum(axis=1, keepdims=True) + 1e-12
        return corrected

    elif method == "mlls_ensemble":
        # ── Ensemble of MLLS-TS Runs (Multi-Init EM) ─────────────────────────
        #
        # EM can converge to different solutions depending on initialization,
        # especially under multimodal posterior distributions or when label
        # shift is severe. This method runs MLLS-TS from 5 different
        # temperature initializations (T ∈ {0.5, 1.0, 2.0, 5.0, 10.0}) and
        # combines the corrected probability matrices via geometric mean.
        #
        # Geometric mean (log-space average) is preferred over arithmetic
        # mean for probability distributions because:
        #   1. It preserves the simplex structure exactly
        #   2. It is the maximum-entropy combination under KL constraints
        #   3. It does not wash out sharp predictions the way arithmetic does
        #
        # Algorithm:
        #   For each T in {0.5, 1.0, 2.0, 5.0, 10.0}:
        #     1. Calibrate: p_cal = softmax(log_p / T)
        #     2. Run Saerens EM to convergence → π_test^(T)
        #     3. Correct: corrected^(T) = y_prob · (π_test^(T) / π_train)
        #   Final: corrected = normalize(exp(mean_T log(corrected^(T))))
        # ─────────────────────────────────────────────────────────────────────

        p     = np.clip(y_prob.astype(np.float64), 1e-12, 1.0)
        log_p = np.log(p)

        all_corrected = []
        T_candidates  = [0.5, 1.0, 2.0, 5.0, 10.0]

        for T_init in T_candidates:
            p_cal = softmax_temperature(log_p, T_init)

            # Saerens EM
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

        # Geometric mean ensemble in log space
        log_ensemble = np.mean([np.log(c + 1e-12) for c in all_corrected], axis=0)
        corrected    = np.exp(log_ensemble)
        corrected   /= corrected.sum(axis=1, keepdims=True) + 1e-12
        return corrected

    else:
        raise ValueError(
            f"Unknown METHOD: {method!r}. "
            "Choose: tabpfn | distpfn | distpfn_t | attpfn | bbse | cspe | "
            "reg_prior | inverse_prior | cal_prior | cal_prior_fast | jcpe | "
            "adapt_prior | flow_prior | rad | rad_single | rad_shuffled | "
            "mlls_ts | em_dirichlet | renyi_prior | mlls_ensemble")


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
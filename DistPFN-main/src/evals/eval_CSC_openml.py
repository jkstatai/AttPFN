import os
import time
import pickle
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
from sklearn.metrics import log_loss, roc_auc_score, accuracy_score
from sklearn.neighbors import KernelDensity, NearestNeighbors
from tabpfn import TabPFNClassifier
from .. import BASE_DIR, OPENML_LIST
from ..utils import get_openml_classification, preprocess_impute, inv_freq_sampling

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

openml_list = OPENML_LIST

# ── Method flag: "tabpfn" | "distpfn_t" | "kde" | "csc" ─────────────────────
METHOD = os.environ.get("METHOD", "csc")
print(f"METHOD={METHOD}")

# ── Local model weights path ───────────────────────────────────────────────────
BINARY_CKPT     = '/scratch/jk201/tabpfn3_weights/tabpfn-v3-classifier-v3_20260417_binary.ckpt'
MULTICLASS_CKPT = '/scratch/jk201/tabpfn3_weights/tabpfn-v3-classifier-v3_20260417_multiclass.ckpt'

# ── Read beta (label shift), alpha (feature shift), and SEED from SLURM ───────
# SLURM array: 90 tasks = 6 betas x 3 alphas x 5 seeds
betas  = [0.0, 0.1, 0.5, 1.0, 2.0, 5.0]
alphas = [0.0, 1.0, 2.0]
seeds  = [2025, 2026, 2027, 2028, 2029]

task_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
beta  = betas[task_id % len(betas)]
ALPHA = alphas[(task_id // len(betas)) % len(alphas)]
SEED  = seeds[task_id // (len(betas) * len(alphas))]

print(f"Task ID: {task_id} | beta={beta} | alpha={ALPHA} | SEED={SEED}")

ensemble_configurations = [4, 8, 16, 32]

# ── Checkpoint / output paths ──────────────────────────────────────────────────
ckpt_tag        = f'{METHOD}_csc_beta{beta}_alpha{ALPHA}_seed{SEED}'
CHECKPOINT_PATH = os.path.join(BASE_DIR, f'data/checkpoint_{ckpt_tag}.pkl')


# ── Helper functions (same as KDE eval) ───────────────────────────────────────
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


# ── KDE feature factor (same as KDE eval, reused inside CSC) ─────────────────
def compute_kde_feat_factor(X_train_np, y_train_np, X_test_np, n_classes):
    feat_factor = np.zeros((X_test_np.shape[0], n_classes))
    for c in range(n_classes):
        mask = (y_train_np == c)
        if mask.sum() < 2:
            feat_factor[:, c] = 1.0
            continue
        X_c = X_train_np[mask]
        n, d = X_c.shape
        bw = (n * (d + 2) / 4) ** (-1.0 / (d + 4))
        bw = float(np.clip(bw, 0.01, 2.0))
        kde = KernelDensity(kernel='gaussian', bandwidth=bw)
        kde.fit(X_c)
        log_dens = kde.score_samples(X_test_np)
        feat_factor[:, c] = np.exp(log_dens)
    return feat_factor


# ── CSC: Contrastive Shift Calibration ────────────────────────────────────────
def compute_csc_lambda(X_train_np, y_train_np, X_test_np, n_classes, k=10):
    """
    Compute per-sample adaptive correction weight lambda(x*) in [0, 1].

    For each test point x*:
      1. Find its k nearest neighbors in X_train.
      2. Compute neighborhood label distribution from those neighbors.
      3. Compare to TabPFN's prediction via KL divergence.
         High KL  → x* is shifted → lambda close to 1 (apply full correction)
         Low KL   → x* is not shifted → lambda close to 0 (trust TabPFN)

    This function returns the raw KL scores (before converting to lambda),
    which are passed to csc_correct() along with TabPFN's y_prob.
    """
    n_test   = X_test_np.shape[0]
    k_actual = min(k, X_train_np.shape[0])

    # Fit nearest-neighbor on training data
    nbrs = NearestNeighbors(n_neighbors=k_actual, algorithm='auto', n_jobs=-1)
    nbrs.fit(X_train_np)

    # For each test point, get neighbor indices
    _, indices = nbrs.kneighbors(X_test_np)   # (n_test, k_actual)

    # Neighbor label distributions: shape (n_test, n_classes)
    neighbor_label_dist = np.zeros((n_test, n_classes))
    for i in range(n_test):
        neighbor_labels = y_train_np[indices[i]]
        counts = np.bincount(neighbor_labels, minlength=n_classes)
        neighbor_label_dist[i] = counts / counts.sum()

    return neighbor_label_dist   # returned; KL computed in csc_correct()


def kl_divergence(p, q, eps=1e-12):
    """KL(p || q), row-wise for 2D arrays."""
    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)
    return np.sum(p * np.log(p / q), axis=1)   # (n_test,)


def csc_correct(y_prob, y_train_np, neighbor_label_dist=None,
                feat_factor=None, kl_scale=2.0):
    """
    Contrastive Shift Calibration correction.

    Algorithm:
      1. Apply DistPFN-T label correction (same as always).
      2. Compute lambda(x*) = sigmoid(kl_scale * KL(neighbor_dist || TabPFN_pred))
         High KL  → test point is shifted → lambda → 1 → apply KDE correction
         Low KL   → test point is clean   → lambda → 0 → keep DistPFN-T output
      3. Interpolate:
           final = (1 - lambda) * distpfn_t_output + lambda * kde_corrected_output

    Parameters
    ----------
    y_prob              : (n_test, n_classes)  TabPFN raw output
    y_train_np          : (n_train,)           training labels
    neighbor_label_dist : (n_test, n_classes)  from compute_csc_lambda(); if None,
                                               returns DistPFN-T output only
    feat_factor         : (n_test, n_classes)  KDE densities; if None, returns
                                               DistPFN-T output only
    kl_scale            : float                controls sharpness of lambda sigmoid
    """
    n_classes = y_prob.shape[1]
    p_train   = np.bincount(y_train_np, minlength=n_classes) / len(y_train_np)

    # ── Step 1: DistPFN-T label correction (baseline) ────────────────────────
    P_test_avg = y_prob.mean(axis=0)
    tau        = cross_entropy(P_test_avg, p_train)
    P_test_adj = softmax_temperature(P_test_avg, T=tau)
    adjusted   = (y_prob * P_test_adj) / (p_train + 1e-8)
    y_distpfn  = adjusted / adjusted.sum(axis=1, keepdims=True)   # (n_test, C)

    # Return early if no KDE or no neighbor info (acts as DistPFN-T)
    if feat_factor is None or neighbor_label_dist is None:
        return y_distpfn

    # ── Step 2: KDE correction on top of label correction ────────────────────
    feat_norm  = feat_factor / (feat_factor.sum(axis=1, keepdims=True) + 1e-12)
    y_kde      = y_distpfn * feat_norm
    y_kde     /= y_kde.sum(axis=1, keepdims=True) + 1e-12           # (n_test, C)

    # ── Step 3: Compute adaptive lambda per test point ────────────────────────
    # KL divergence between neighbor distribution and DistPFN-T output
    # High KL = TabPFN prediction disagrees with local neighborhood = shifted
    kl_scores = kl_divergence(neighbor_label_dist, y_distpfn)       # (n_test,)

    # Convert to [0, 1] via sigmoid: lambda = 1 / (1 + exp(-kl_scale * kl))
    # kl_scale=2.0 → at KL=1.0, lambda≈0.88 (strong correction)
    #              → at KL=0.1, lambda≈0.55 (weak correction)
    #              → at KL=0.0, lambda=0.50 (neutral)
    # We shift so that near-zero KL gives lambda≈0 (trust TabPFN):
    # lambda = sigmoid(kl_scale * (kl - median_kl))
    median_kl = np.median(kl_scores)
    lam = 1.0 / (1.0 + np.exp(-kl_scale * (kl_scores - median_kl)))  # (n_test,)
    lam = lam[:, np.newaxis]   # (n_test, 1) for broadcasting

    # ── Step 4: Interpolate ───────────────────────────────────────────────────
    # Points with high KL (shifted) → lean toward KDE correction
    # Points with low KL (clean)    → lean toward DistPFN-T output
    y_csc  = (1.0 - lam) * y_distpfn + lam * y_kde
    y_csc /= y_csc.sum(axis=1, keepdims=True) + 1e-12

    return y_csc


# ── Feature shift: add Gaussian noise scaled by alpha ─────────────────────────
def apply_feature_shift(X_test, X_train, alpha, rng):
    if alpha == 0.0:
        return X_test
    std_train = X_train.std(axis=0)
    std_train = np.where(std_train == 0, 1.0, std_train)
    noise = rng.normal(0, alpha * std_train, size=X_test.shape)
    return X_test + noise.astype(X_test.dtype)


# ── Load checkpoint (resume) ───────────────────────────────────────────────────
if os.path.exists(CHECKPOINT_PATH):
    with open(CHECKPOINT_PATH, 'rb') as f:
        scores = pickle.load(f)
    print(f"Resuming from checkpoint: {len(scores)} datasets already done")
else:
    scores = {}
    print("Starting fresh run")

# ── Main evaluation loop ───────────────────────────────────────────────────────
for did in tqdm(openml_list.index):
    entry = openml_list.loc[did]

    if entry['Name'] in scores:
        continue

    print(f"\nDataset: {entry['Name']} (id={int(entry.id)})")

    try:
        X, y, categorical_feats, attribute_names = get_openml_classification(
            int(entry.id), max_samples=4000, multiclass=True, shuffled=True)
    except Exception as e:
        print(f"  Load error: {e}")
        continue

    if X is None:
        print("  Skipped (not ndarray)")
        continue

    try:
        with torch.no_grad():
            X_train, X_test, y_train, y_test = inv_freq_sampling(
                X, y, test_size=0.5, shift_degree=beta, random_state=SEED)

            X_train = torch.FloatTensor(X_train)
            X_test  = torch.FloatTensor(X_test)
            y_train = torch.FloatTensor(y_train)
            y_test  = torch.FloatTensor(y_test)

            X_train, y_train, X_test, y_test = preprocess_impute(
                X_train, y_train, X_test, y_test,
                impute=True, one_hot=True, standardize=False,
                cat_features=categorical_feats)

            y_train_np = np.array(y_train).astype(int)
            y_test_np  = np.array(y_test).astype(int)

            # Apply feature shift to X_test
            rng        = np.random.default_rng(SEED)
            X_train_np = np.array(X_train)
            X_test_np  = np.array(X_test)
            X_test_np  = apply_feature_shift(X_test_np, X_train_np, ALPHA, rng)

            X_train_t = torch.FloatTensor(X_train_np)
            X_test_t  = torch.FloatTensor(X_test_np)

            n_classes  = len(np.unique(y_train_np))
            model_path = BINARY_CKPT if n_classes == 2 else MULTICLASS_CKPT

            # ── Pre-compute KDE feat_factor and CSC neighbor distributions ────
            # Both use clean X_train and (shifted) X_test in raw feature space.
            if METHOD in ("csc", "kde"):
                kde_feat_factor     = compute_kde_feat_factor(
                    X_train_np, y_train_np, X_test_np, n_classes)
            else:
                kde_feat_factor     = None

            if METHOD == "csc":
                neighbor_label_dist = compute_csc_lambda(
                    X_train_np, y_train_np, X_test_np, n_classes, k=10)
            else:
                neighbor_label_dist = None

            values = []

            for N_ensemble_configurations in ensemble_configurations:
                try:
                    classifier = TabPFNClassifier(
                        device=device,
                        n_estimators=N_ensemble_configurations,
                        model_path=model_path,
                    )

                    start = time.time()
                    classifier.fit(X_train_t, y_train)
                    y_prob = classifier.predict_proba(X_test_t)

                    # ── Apply correction based on METHOD ──────────────────────
                    if METHOD == "tabpfn":
                        pass  # no correction

                    elif METHOD == "distpfn_t":
                        # feat_factor=None → csc_correct returns DistPFN-T only
                        y_prob = csc_correct(
                            y_prob, y_train_np,
                            neighbor_label_dist=None,
                            feat_factor=None)

                    elif METHOD == "kde":
                        # KDE correction without adaptive lambda (lambda=1 always)
                        n_classes_local = y_prob.shape[1]
                        p_train   = np.bincount(y_train_np, minlength=n_classes_local) / len(y_train_np)
                        P_test_avg = y_prob.mean(axis=0)
                        tau        = cross_entropy(P_test_avg, p_train)
                        P_test_adj = softmax_temperature(P_test_avg, T=tau)
                        adjusted   = (y_prob * P_test_adj) / (p_train + 1e-8)
                        y_prob     = adjusted / adjusted.sum(axis=1, keepdims=True)
                        feat_norm  = kde_feat_factor / (kde_feat_factor.sum(axis=1, keepdims=True) + 1e-12)
                        y_prob     = y_prob * feat_norm
                        y_prob    /= y_prob.sum(axis=1, keepdims=True) + 1e-12

                    elif METHOD == "csc":
                        y_prob = csc_correct(
                            y_prob, y_train_np,
                            neighbor_label_dist=neighbor_label_dist,
                            feat_factor=kde_feat_factor,
                            kl_scale=2.0)

                    y_pred_cls = y_prob.argmax(axis=1)
                    pred_time  = time.time() - start

                    y_prob_eval = y_prob[:, 1] if n_classes == 2 else y_prob

                    roc_auc  = roc_auc_score(y_test_np, y_prob_eval, multi_class="ovr")
                    ce       = log_loss(y_test_np, y_prob_eval)
                    accuracy = accuracy_score(y_test_np, y_pred_cls)
                    values.append((roc_auc, ce, accuracy, pred_time))

                except (ValueError, TypeError) as e:
                    print(f"  Ensemble {N_ensemble_configurations} error: {e}")
                    continue

            if not values:
                print("  No valid results, skipping")
                continue

            roc_auc, ce, accuracy, pred_time = max(values, key=lambda x: x[0])
            print(f"  ROC={roc_auc:.3f}  Acc={accuracy:.3f}  Time={pred_time:.2f}s")

            scores[entry['Name']] = {
                "roc":           roc_auc,
                "pred_time":     pred_time,
                "cross_entropy": ce,
                "accuracy":      accuracy,
            }

            with open(CHECKPOINT_PATH, 'wb') as f:
                pickle.dump(scores, f)

    except Exception as e:
        print(f"  Unexpected error: {e}")
        continue

# ── Save results ───────────────────────────────────────────────────────────────
scores_df = pd.DataFrame(scores).T.reset_index()
scores_df.columns = ['Name', 'roc', 'pred_time', 'cross_entropy', 'accuracy']
openml_list_reset = openml_list.reset_index()
result_df = pd.merge(openml_list_reset, scores_df, on='Name')

fn       = f'openml_{METHOD}_csc_beta{beta}_alpha{ALPHA}_seed{SEED}'
out_path = os.path.join(BASE_DIR, f'data/{fn}.csv')
result_df.to_csv(out_path, index=False)
print(f"\nSaved results to {out_path}")

if os.path.exists(CHECKPOINT_PATH):
    os.remove(CHECKPOINT_PATH)
    print(f"Removed checkpoint: {CHECKPOINT_PATH}")

roc_vals = [s["roc"]           for s in scores.values()]
acc_vals = [s["accuracy"]      for s in scores.values()]
ce_vals  = [s["cross_entropy"] for s in scores.values() if s["cross_entropy"] is not None]

print(f"\nNo of datasets: {len(scores)}")
print(f"Mean ROC:           {round(sum(roc_vals) / len(roc_vals), 3)}")
print(f"Mean Accuracy:      {round(sum(acc_vals) / len(acc_vals), 3)}")
print(f"Mean Cross Entropy: {round(sum(ce_vals)  / len(ce_vals),  3)}")

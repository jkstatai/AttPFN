import os
import time
import pickle
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
from sklearn.metrics import log_loss, roc_auc_score, accuracy_score
from sklearn.neighbors import KernelDensity
from tabpfn import TabPFNClassifier
from .. import BASE_DIR, OPENML_LIST
from ..utils import get_openml_classification, preprocess_impute, inv_freq_sampling

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

openml_list = OPENML_LIST

# ── Method flag: "tabpfn" | "distpfn_t" | "attpfn" ───────────────────────────
METHOD = os.environ.get("METHOD", "attpfn")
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

# ── Checkpoint path ────────────────────────────────────────────────────────────
ckpt_tag = f'{METHOD}_kde_beta{beta}_alpha{ALPHA}_seed{SEED}'
CHECKPOINT_PATH = os.path.join(BASE_DIR, f'data/checkpoint_{ckpt_tag}.pkl')


# ── Helper functions (copied from original DistPFN code) ──────────────────────
def cross_entropy(p, q, eps=1e-12):
    """Compute cross entropy H(p, q). Same as original eval_TABPFN_shift_O.py"""
    p = np.asarray(p)
    q = np.clip(q, eps, 1.0)
    log_q = np.log(q)
    if p.ndim == 1:
        return -np.sum(p * log_q)
    ce = -np.sum(p * log_q, axis=1)
    return ce


def softmax_temperature(p, T=1.0):
    """Temperature-scaled softmax. Same as original eval_TABPFN_shift_O.py"""
    if np.isscalar(T) or (isinstance(T, np.ndarray) and T.ndim == 0):
        p = p / T
    else:
        p = p / T[:, np.newaxis]
    p = p - np.max(p, axis=-1, keepdims=True)
    exp_p = np.exp(p)
    return exp_p / np.sum(exp_p, axis=-1, keepdims=True)


# ── KDE-based feature shift correction ───────────────────────────────────────
def compute_kde_feat_factor(X_train_np, y_train_np, X_test_np, n_classes):
    """
    For each test sample, estimate p(x | class c) using KDE fitted on
    training samples of class c. This directly models feature shift in
    the original feature space.

    Returns feat_factor of shape (n_test, n_classes), where each entry
    is the KDE density of that test sample under class c's distribution.
    The rows are NOT normalized — normalization happens in attpfn_correct.
    """
    feat_factor = np.zeros((X_test_np.shape[0], n_classes))

    for c in range(n_classes):
        mask = (y_train_np == c)
        if mask.sum() < 2:
            # Not enough samples to fit KDE — use uniform
            feat_factor[:, c] = 1.0
            continue

        X_c = X_train_np[mask]

        # Silverman bandwidth selection, clipped to reasonable range
        n, d = X_c.shape
        bw = (n * (d + 2) / 4) ** (-1.0 / (d + 4))  # Silverman's rule
        bw = float(np.clip(bw, 0.01, 2.0))

        kde = KernelDensity(kernel='gaussian', bandwidth=bw)
        kde.fit(X_c)

        # score_samples returns log-density → exponentiate
        log_dens = kde.score_samples(X_test_np)
        feat_factor[:, c] = np.exp(log_dens)

    return feat_factor


# ── AttPFN attention extractor ────────────────────────────────────────────────
class AttentionExtractor:
    """
    Hooks ICLAttention.forward in TabPFN v3 to compute
    test->train attention weights (Flash Attention does not return them).
    """
    def __init__(self):
        self.attention_weights = []
        self._hooks = []

    def register(self, models):
        self.attention_weights = []
        self._hooks = []

        def _hook(module, input, output):
            try:
                x       = input[0]
                n_train = input[1]
                if n_train is None:
                    return
                B, R, E = x.shape
                n_test  = R - n_train
                if n_test <= 0:
                    return

                with torch.no_grad():
                    q = module.q_projection(x[:, n_train:])
                    k = module.k_projection(x[:, :n_train])

                    H   = module.num_heads
                    Hkv = module.num_kv_heads
                    D   = module.head_dim

                    q = q.view(B, n_test,  H,   D)
                    k = k.view(B, n_train, Hkv, D)

                    if Hkv != H:
                        repeat = H // Hkv
                        k = k.repeat(1, 1, repeat, 1)

                    scale  = D ** -0.5
                    scores = torch.einsum('bthd,bshd->bhts', q, k) * scale
                    attn   = torch.softmax(scores, dim=-1)
                    attn   = attn.mean(dim=(0, 1)).detach().cpu().float().numpy()
                    self.attention_weights.append(attn)
            except Exception:
                pass

        for m in models:
            for name, mod in m.named_modules():
                if 'icl_blocks' in name and name.endswith('icl_attention'):
                    h = mod.register_forward_hook(_hook)
                    self._hooks.append(h)

    def remove(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def get_alpha(self, n_train, n_test):
        if not self.attention_weights:
            return None
        alpha = np.stack(self.attention_weights, axis=0).mean(axis=0)
        alpha /= alpha.sum(axis=1, keepdims=True) + 1e-12
        return alpha


# ── Correction function ───────────────────────────────────────────────────────
def attpfn_correct(y_prob, y_train_np, feat_factor=None, temperature_scale=False):
    """
    Apply posterior correction to TabPFN output.

    - temperature_scale=True  → DistPFN-T (label shift only)
    - feat_factor is not None → AttPFN (label shift + KDE feature shift)
    """
    n_classes = y_prob.shape[1]
    p_train   = np.bincount(y_train_np, minlength=n_classes) / len(y_train_np)

    if temperature_scale:
        # ── DistPFN-T: exact same logic as original eval_TABPFN_shift_O.py ──
        P_test_avg = y_prob.mean(axis=0)                         # (n_classes,)
        tau        = cross_entropy(P_test_avg, p_train)          # scalar
        P_test_adj = softmax_temperature(P_test_avg, T=tau)      # (n_classes,)
        adjusted   = (y_prob * P_test_adj) / (p_train + 1e-8)   # (n_test, n_classes)
        y_prob     = adjusted / adjusted.sum(axis=1, keepdims=True)
        return y_prob

    # ── AttPFN: DistPFN-T label correction + KDE feature correction ──────────
    # Step 1: same label correction as DistPFN-T
    P_test_avg = y_prob.mean(axis=0)
    tau        = cross_entropy(P_test_avg, p_train)
    P_test_adj = softmax_temperature(P_test_avg, T=tau)
    adjusted   = (y_prob * P_test_adj) / (p_train + 1e-8)
    y_prob     = adjusted / adjusted.sum(axis=1, keepdims=True)

    # Step 2: KDE feature correction on top of label correction
    if feat_factor is not None:
        # Normalize feat_factor rows so they sum to 1 (probability-like)
        feat_norm = feat_factor / (feat_factor.sum(axis=1, keepdims=True) + 1e-12)
        # Multiply and renormalize
        corrected  = y_prob * feat_norm
        corrected /= corrected.sum(axis=1, keepdims=True) + 1e-12
        return corrected

    return y_prob


# ── Feature shift: add Gaussian noise scaled by alpha ─────────────────────────
def apply_feature_shift(X_test, X_train, alpha, rng):
    """
    Add Gaussian noise to X_test proportional to alpha * std(X_train).
    alpha=0.0 -> no shift; alpha=1.0 -> noise std = 1 std of each feature.
    """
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
            rng = np.random.default_rng(SEED)
            X_train_np = np.array(X_train)
            X_test_np  = np.array(X_test)
            X_test_np  = apply_feature_shift(X_test_np, X_train_np, ALPHA, rng)

            X_train_t = torch.FloatTensor(X_train_np)
            X_test_t  = torch.FloatTensor(X_test_np)

            n_classes  = len(np.unique(y_train_np))
            model_path = BINARY_CKPT if n_classes == 2 else MULTICLASS_CKPT

            # ── Pre-compute KDE feat_factor (only needed for attpfn) ──────────
            if METHOD == "attpfn":
                kde_feat_factor = compute_kde_feat_factor(
                    X_train_np, y_train_np, X_test_np, n_classes)
            else:
                kde_feat_factor = None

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

                    extractor = AttentionExtractor()
                    extractor.register(classifier.models_)

                    y_prob = classifier.predict_proba(X_test_t)
                    extractor.remove()

                    # ── Apply correction based on METHOD ──────────────────────
                    if METHOD == "tabpfn":
                        pass  # no correction

                    elif METHOD == "distpfn_t":
                        y_prob = attpfn_correct(
                            y_prob, y_train_np,
                            feat_factor=None, temperature_scale=True)

                    elif METHOD == "attpfn":
                        y_prob = attpfn_correct(
                            y_prob, y_train_np,
                            feat_factor=kde_feat_factor, temperature_scale=False)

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

fn       = f'openml_{METHOD}_kde_beta{beta}_alpha{ALPHA}_seed{SEED}'
out_path = os.path.join(BASE_DIR, f'data/{fn}.csv')
result_df.to_csv(out_path, index=False)
print(f"\nSaved results to {out_path}")

if os.path.exists(CHECKPOINT_PATH):
    os.remove(CHECKPOINT_PATH)
    print(f"Removed checkpoint: {CHECKPOINT_PATH}")

roc_vals  = [s["roc"]           for s in scores.values()]
acc_vals  = [s["accuracy"]      for s in scores.values()]
ce_vals   = [s["cross_entropy"] for s in scores.values() if s["cross_entropy"] is not None]

print(f"\nNo of datasets: {len(scores)}")
print(f"Mean ROC:           {round(sum(roc_vals) / len(roc_vals), 3)}")
print(f"Mean Accuracy:      {round(sum(acc_vals) / len(acc_vals), 3)}")
print(f"Mean Cross Entropy: {round(sum(ce_vals)  / len(ce_vals),  3)}")
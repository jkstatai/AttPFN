"""
eval_save_probs_naicl_est.py
----------------------------
Stage 1 (NAICL-Est variant): same as eval_save_probs_naicl.py but
alpha is ESTIMATED from X_train / X_test variance instead of being
used directly.

Differences from eval_save_probs_naicl.py:
  1. Same 90-job grid (6 betas × 3 alphas × 5 seeds).
  2. true ALPHA is used to corrupt X_test (X_test_noisy), simulating real-world.
  3. estimate_alpha(X_train, X_test_noisy) computes alpha_est per dataset.
  4. alpha_est (NOT true ALPHA) is used in augment_train_context and apply_feature_shift.
  5. Both alpha_est and true_alpha stored in pkl for post-hoc comparison.
  6. Save path: probs_beta{beta}_alpha{ALPHA}_seed{SEED}_naicl_est.pkl

GPU required. Run this ONCE — subsequent methods load from the .pkl.

SLURM: 90 tasks = 6 betas × 3 alphas × 5 seeds
  sbatch --array=0-89 run_save_probs_naicl_est.sh
"""

import os
import pickle
import numpy as np
from tqdm import tqdm
import torch
from sklearn.metrics import roc_auc_score

from tabpfn import TabPFNClassifier

from .. import BASE_DIR, OPENML_LIST
from ..utils import get_openml_classification, preprocess_impute, inv_freq_sampling

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
openml_list = OPENML_LIST

BINARY_CKPT     = '/scratch/jk201/tabpfn3_weights/tabpfn-v3-classifier-v3_20260417_binary.ckpt'
MULTICLASS_CKPT = '/scratch/jk201/tabpfn3_weights/tabpfn-v3-classifier-v3_20260417_multiclass.ckpt'

MC_K = 32
print(f"MC_K={MC_K} (fixed)")

# ── Shift grid — same as oracle NAICL ────────────────────────────────────────
betas  = [0.0, 0.1, 0.5, 1.0, 2.0, 5.0]
alphas = [0.0, 1.0, 2.0]
seeds  = [2025, 2026, 2027, 2028, 2029]

task_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
beta    = betas[task_id % len(betas)]
ALPHA   = alphas[(task_id // len(betas)) % len(alphas)]
SEED    = seeds[task_id // (len(betas) * len(alphas))]

print(f"Task ID: {task_id} | beta={beta} | true_alpha={ALPHA} | SEED={SEED}")

# ── Output path ───────────────────────────────────────────────────────────────
PROBS_DIR = os.path.join(BASE_DIR, 'data/probs')
os.makedirs(PROBS_DIR, exist_ok=True)
SAVE_PATH = os.path.join(PROBS_DIR, f'probs_beta{beta}_alpha{ALPHA}_seed{SEED}_naicl_est.pkl')

if os.path.exists(SAVE_PATH):
    with open(SAVE_PATH, 'rb') as f:
        saved = pickle.load(f)
    print(f"Resuming: {len(saved)} datasets already done")
else:
    saved = {}
    print("Starting fresh")


# ── Helpers ───────────────────────────────────────────────────────────────────
def corrupt_test(X_test, X_train, alpha, seed):
    """Add feature noise to X_test using true alpha. Simulates real-world corrupted test set."""
    if alpha == 0.0:
        return X_test
    std_train = X_train.std(axis=0)
    std_train = np.where(std_train == 0, 1.0, std_train)
    rng = np.random.default_rng([seed, 88888])
    noise = rng.normal(0, alpha * std_train, size=X_test.shape)
    return X_test + noise.astype(X_test.dtype)


def estimate_alpha(X_train, X_test_noisy):
    """
    Estimate alpha from the variance difference between X_test_noisy and X_train.
    Assumes: var(X_test_noisy) = var(X_train_clean) + alpha^2 * var(X_train)
             and var(X_train_clean) ≈ var(X_train).
    Returns a scalar alpha_est >= 0.
    """
    std_train = X_train.std(axis=0)
    std_train = np.where(std_train == 0, 1.0, std_train)
    var_diff  = np.maximum(X_test_noisy.var(axis=0) - X_train.var(axis=0), 0.0)
    alpha_per_feat = np.sqrt(var_diff) / std_train
    return float(np.mean(alpha_per_feat))


def apply_feature_shift(X_test_noisy, X_train, alpha, rng):
    """Add additional Gaussian noise scaled by alpha * std(X_train) to X_test_noisy."""
    if alpha == 0.0:
        return X_test_noisy
    std_train = X_train.std(axis=0)
    std_train = np.where(std_train == 0, 1.0, std_train)
    noise = rng.normal(0, alpha * std_train, size=X_test_noisy.shape)
    return X_test_noisy + noise.astype(X_test_noisy.dtype)


def augment_train_context(X_train, y_train, alpha, seed):
    """
    NAICL: augment X_train with a noisy copy.
    Returns X_train_aug (2x rows) and y_train_aug (same labels repeated).
    For alpha=0, returns original X_train and y_train unchanged.
    """
    if alpha == 0.0:
        return X_train, y_train

    std_train = X_train.std(axis=0)
    std_train = np.where(std_train == 0, 1.0, std_train)

    rng_aug = np.random.default_rng([seed, 99999])
    noise = rng_aug.normal(0, alpha * std_train, size=X_train.shape)
    X_train_noisy = X_train + noise.astype(X_train.dtype)

    X_train_aug = np.vstack([X_train, X_train_noisy])
    y_train_aug  = np.concatenate([y_train, y_train])

    return X_train_aug, y_train_aug


class AttentionExtractor:
    """Registers forward hooks on TabPFN ICL attention layers to capture weights."""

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
                        k = k.repeat(1, 1, H // Hkv, 1)
                    scores = torch.einsum('bthd,bshd->bhts', q, k) * (D ** -0.5)
                    attn   = torch.softmax(scores, dim=-1)
                    attn   = attn.mean(dim=(0, 1)).detach().cpu().float().numpy()
                    self.attention_weights.append(attn)
            except Exception:
                pass

        for m in models:
            for name, mod in m.named_modules():
                if 'icl_blocks' in name and name.endswith('icl_attention'):
                    self._hooks.append(mod.register_forward_hook(_hook))

    def remove(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def get_attn(self):
        """Average attention across all captured layers. Shape: (n_test, n_train)."""
        if not self.attention_weights:
            return None
        attn = np.stack(self.attention_weights, axis=0).mean(axis=0)
        attn /= attn.sum(axis=1, keepdims=True) + 1e-12
        return attn


# ── Main loop ─────────────────────────────────────────────────────────────────
for did in tqdm(openml_list.index):
    entry = openml_list.loc[did]
    if entry['Name'] in saved:
        continue

    try:
        X, y, categorical_feats, _ = get_openml_classification(
            int(entry.id), max_samples=4000, multiclass=True, shuffled=True)
    except Exception as e:
        print(f"  Load error [{entry['Name']}]: {e}")
        continue

    if X is None:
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

            X_train_np = np.array(X_train)
            X_test_np  = np.array(X_test)  # clean X_test

            n_classes  = len(np.unique(y_train_np))
            model_path = BINARY_CKPT if n_classes == 2 else MULTICLASS_CKPT

            # ── Step 1: corrupt X_test with true alpha (simulates real world) ─
            X_test_noisy = corrupt_test(X_test_np, X_train_np, ALPHA, SEED)

            # ── Step 2: estimate alpha from noisy X_test ──────────────────────
            alpha_est = estimate_alpha(X_train_np, X_test_noisy)
            print(f"  [{entry['Name']}] true_alpha={ALPHA}  alpha_est={alpha_est:.3f}")

            # ── Step 3: NAICL augment using alpha_est (not true ALPHA) ────────
            X_train_aug, y_train_aug = augment_train_context(
                X_train_np, y_train_np, alpha_est, SEED)
            print(f"  [{entry['Name']}] X_train: {X_train_np.shape} → aug: {X_train_aug.shape}")

            k_samples = MC_K

            best_roc   = -1
            best_entry = None

            for N in [4, 8, 16, 32]:
                try:
                    clf = TabPFNClassifier(
                        device=device, n_estimators=N, model_path=model_path)

                    clf.fit(torch.FloatTensor(X_train_aug),
                            torch.FloatTensor(y_train_aug))

                    prob_accum = None
                    attn_accum = None
                    attn_count = 0

                    for k in range(k_samples):
                        rng_k    = np.random.default_rng([SEED, k])
                        # MC loop: add noise to noisy X_test using alpha_est
                        X_test_k = apply_feature_shift(X_test_noisy, X_train_np, alpha_est, rng_k)

                        extractor = AttentionExtractor()
                        extractor.register(clf.models_)
                        y_prob_k = clf.predict_proba(torch.FloatTensor(X_test_k))
                        extractor.remove()
                        attn_k   = extractor.get_attn()

                        if prob_accum is None:
                            prob_accum = y_prob_k.astype(np.float64)
                        else:
                            prob_accum += y_prob_k.astype(np.float64)

                        if attn_k is not None:
                            if attn_accum is None:
                                attn_accum = attn_k.astype(np.float64)
                            else:
                                attn_accum += attn_k.astype(np.float64)
                            attn_count += 1

                    y_prob  = (prob_accum / k_samples).astype(np.float32)
                    y_prob /= y_prob.sum(axis=1, keepdims=True) + 1e-12

                    attn = None
                    if attn_accum is not None and attn_count > 0:
                        attn  = (attn_accum / attn_count).astype(np.float32)
                        attn /= attn.sum(axis=1, keepdims=True) + 1e-12

                    y_eval = y_prob[:, 1] if n_classes == 2 else y_prob
                    roc    = roc_auc_score(y_test_np, y_eval, multi_class="ovr")

                    if roc > best_roc:
                        best_roc   = roc
                        best_entry = {
                            'y_prob':      y_prob,
                            'attn':        attn,
                            'y_train_np':  y_train_np,
                            'y_test_np':   y_test_np,
                            'n_classes':   n_classes,
                            'alpha_est':   alpha_est,   # estimated alpha
                            'true_alpha':  ALPHA,       # true alpha for validation
                            'X_train_np':  X_train_np,
                            'X_test_np':   X_test_noisy,
                        }
                except Exception as e:
                    print(f"  N={N} error [{entry['Name']}]: {e}")
                    continue

            if best_entry:
                saved[entry['Name']] = best_entry
                with open(SAVE_PATH, 'wb') as f:
                    pickle.dump(saved, f)
                print(f"  {entry['Name']}: ROC={best_roc:.3f}  true_alpha={ALPHA}  alpha_est={alpha_est:.3f}")

    except Exception as e:
        print(f"  Unexpected [{entry['Name']}]: {e}")
        continue

print(f"\nDone. Saved {len(saved)} datasets → {SAVE_PATH}")

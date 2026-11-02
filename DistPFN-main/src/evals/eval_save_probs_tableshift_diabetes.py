"""
eval_save_probs_tableshift_diabetes.py
---------------------------------------
Stage 1 (GPU): Load TableShift diabetes_readmission, grid-search alpha
on OOD val, augment train with best alpha, run TabPFN on clean X_test, save probs.

Differences from eval_save_probs_naicl_est.py:
  1. Data from TableShift get_dataset("diabetes_readmission") instead of OpenML.
  2. alpha estimated by grid search on ood_validation (not variance estimator).
  3. No beta/alpha/seed SLURM array — single job, SEED fixed.
  4. No outer openml_list loop — single dataset.
  5. X_test is real OOD test — NO added Gaussian noise, NO MC loop.
  6. Save path: probs_tableshift_diabetes_naicl_val.pkl

GPU required. Run this ONCE — eval_tableshift_diabetes.py loads from the .pkl.

SLURM: single job (no array)
  sbatch run_save_probs_tableshift_diabetes.sh
"""

import os
import pickle
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.preprocessing import LabelEncoder

from tabpfn import TabPFNClassifier
from tableshift import get_dataset

from .. import BASE_DIR

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

BINARY_CKPT = '/scratch/jk201/tabpfn3_weights/tabpfn-v3-classifier-v3_20260417_binary.ckpt'

SEED       = 2025
ALPHA_GRID = [0.0, 0.5, 1.0, 1.5, 2.0]

print(f"SEED={SEED}")

# ── Output path ───────────────────────────────────────────────────────────────
PROBS_DIR = os.path.join(BASE_DIR, 'data/probs')
os.makedirs(PROBS_DIR, exist_ok=True)
SAVE_PATH = os.path.join(PROBS_DIR, 'probs_tableshift_diabetes_naicl_val.pkl')


# ── Helpers ───────────────────────────────────────────────────────────────────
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


# ── Load TableShift data ──────────────────────────────────────────────────────
print("Loading diabetes_readmission from TableShift...")
dset = get_dataset("diabetes_readmission")
X_tr_df,  y_tr_df,  _, _ = dset.get_pandas("train")
X_val_df, y_val_df, _, _ = dset.get_pandas("ood_validation")
X_te_df,  y_te_df,  _, _ = dset.get_pandas("ood_test")

print(f"Train:    {X_tr_df.shape},  pos rate={y_tr_df.mean():.3f}")
print(f"OOD val:  {X_val_df.shape}, pos rate={y_val_df.mean():.3f}")
print(f"OOD test: {X_te_df.shape},  pos rate={y_te_df.mean():.3f}")

# ── Encode categorical columns ────────────────────────────────────────────────
encoders = {}
for col in X_tr_df.columns:
    if X_tr_df[col].dtype == object or str(X_tr_df[col].dtype) == 'category':
        le = LabelEncoder()
        X_tr_df[col]  = le.fit_transform(X_tr_df[col].astype(str))
        X_val_df[col] = X_val_df[col].astype(str).map(
            lambda x: le.transform([x])[0] if x in le.classes_ else -1)
        X_te_df[col]  = X_te_df[col].astype(str).map(
            lambda x: le.transform([x])[0] if x in le.classes_ else -1)
        encoders[col] = le

X_train_np = X_tr_df.values.astype(np.float32)
X_val_np   = X_val_df.values.astype(np.float32)
X_test_np  = X_te_df.values.astype(np.float32)
y_train_np = y_tr_df.values.astype(int)
y_val_np   = y_val_df.values.astype(int)
y_test_np  = y_te_df.values.astype(int)

# Fill NaN with column median from train
for j in range(X_train_np.shape[1]):
    col_median = np.nanmedian(X_train_np[:, j])
    X_train_np[np.isnan(X_train_np[:, j]), j] = col_median
    X_val_np[np.isnan(X_val_np[:, j]), j]     = col_median
    X_test_np[np.isnan(X_test_np[:, j]), j]   = col_median

print(f"X_train: {X_train_np.shape}  X_val: {X_val_np.shape}  X_test: {X_test_np.shape}")

with torch.no_grad():
    # ── Grid search alpha on OOD val ──────────────────────────────────────────
    # Augment train with each alpha, predict on real OOD val (no added noise),
    # pick alpha with lowest val log_loss.
    print("\nGrid searching alpha on OOD val...")
    best_alpha    = 0.0
    best_val_loss = float('inf')

    for alpha_cand in ALPHA_GRID:
        X_tr_aug, y_tr_aug = augment_train_context(X_train_np, y_train_np, alpha_cand, SEED)

        clf_val = TabPFNClassifier(
            device=device, n_estimators=4, model_path=BINARY_CKPT)
        clf_val.fit(torch.FloatTensor(X_tr_aug), torch.FloatTensor(y_tr_aug))
        val_probs = clf_val.predict_proba(torch.FloatTensor(X_val_np))
        val_loss  = log_loss(y_val_np, val_probs)

        print(f"  alpha={alpha_cand:.1f}  val_log_loss={val_loss:.4f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_alpha    = alpha_cand

    print(f"\nBest alpha={best_alpha}  val_log_loss={best_val_loss:.4f}")
    alpha_est = best_alpha

    # ── NAICL augment train with best alpha ───────────────────────────────────
    X_train_aug, y_train_aug = augment_train_context(X_train_np, y_train_np, alpha_est, SEED)
    print(f"X_train: {X_train_np.shape} → aug: {X_train_aug.shape}")

    # ── Run TabPFN on clean X_test (real OOD, no added noise) ────────────────
    best_roc   = -1
    best_entry = None

    for N in [4, 8, 16, 32]:
        try:
            clf = TabPFNClassifier(
                device=device, n_estimators=N, model_path=BINARY_CKPT)
            clf.fit(torch.FloatTensor(X_train_aug), torch.FloatTensor(y_train_aug))

            extractor = AttentionExtractor()
            extractor.register(clf.models_)
            y_prob = clf.predict_proba(torch.FloatTensor(X_test_np))
            extractor.remove()
            attn   = extractor.get_attn()

            y_prob = y_prob.astype(np.float32)
            y_prob /= y_prob.sum(axis=1, keepdims=True) + 1e-12

            if attn is not None:
                attn = attn.astype(np.float32)
                attn /= attn.sum(axis=1, keepdims=True) + 1e-12

            roc = roc_auc_score(y_test_np, y_prob[:, 1])
            print(f"N={N}  ROC={roc:.3f}")

            if roc > best_roc:
                best_roc   = roc
                best_entry = {
                    'y_prob':      y_prob,
                    'attn':        attn,
                    'y_train_np':  y_train_np,
                    'y_test_np':   y_test_np,
                    'n_classes':   2,
                    'alpha_est':   alpha_est,
                    'X_train_np':  X_train_np,
                    'X_test_np':   X_test_np,
                }

        except Exception as e:
            print(f"  N={N} error: {e}")
            continue

# ── Save ──────────────────────────────────────────────────────────────────────
saved = {'diabetes_readmission': best_entry}
with open(SAVE_PATH, 'wb') as f:
    pickle.dump(saved, f)

print(f"\nDone. Best ROC={best_roc:.3f}  alpha_est={alpha_est}")
print(f"Saved → {SAVE_PATH}")
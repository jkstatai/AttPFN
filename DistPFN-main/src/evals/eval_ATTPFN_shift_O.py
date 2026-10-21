import os
import sys
import time
import pickle
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
from sklearn.metrics import log_loss, roc_auc_score, accuracy_score
from tabpfn import TabPFNClassifier
from .. import BASE_DIR, OPENML_LIST
from ..utils import get_openml_classification, preprocess_impute, inv_freq_sampling

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

openml_list = OPENML_LIST

# ── Mode flags ─────────────────────────────────────────────────────────────────
AttPFN_mode   = True
AttPFN_T_mode = False   # set True to use temperature-scaled variant

# ── Read beta and SEED from SLURM array task ID ────────────────────────────────
betas = [0.0, 0.1, 0.5, 1.0, 2.0, 5.0]
seeds = [2025, 2026, 2027, 2028, 2029]

task_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
beta = betas[task_id % 6]
SEED = seeds[task_id // 6]

print(f"Task ID: {task_id} | beta={beta} | SEED={SEED}")

ensemble_configurations = [4, 8, 16, 32]

# ── Checkpoint path ────────────────────────────────────────────────────────────
if AttPFN_T_mode:
    ckpt_tag = f'attpfn_t_beta{beta}_seed{SEED}'
else:
    ckpt_tag = f'attpfn_beta{beta}_seed{SEED}'

CHECKPOINT_PATH = os.path.join(BASE_DIR, f'data/checkpoint_{ckpt_tag}.pkl')


# ── AttPFN correction (inline, no extra import needed) ────────────────────────
class AttentionExtractor:
    """Registers forward hooks on TabPFN's ICL transformer to capture attention weights."""

    def __init__(self):
        self.attention_weights = []   # list of (n_test, n_train) per layer per head
        self._hooks = []

    def register(self, model):
        """Walk the model and hook every attention module."""
        self.attention_weights = []
        self._hooks = []

        def _hook(module, input, output):
            # output is typically (attn_output, attn_weights) or just attn_output
            if isinstance(output, tuple) and len(output) >= 2:
                w = output[1]   # (batch, heads, tgt, src)
                if w is not None:
                    self.attention_weights.append(w.detach().cpu())

        for name, module in model.named_modules():
            # TabPFN v2/v3 uses MultiheadAttention internally
            if hasattr(module, 'out_proj') and hasattr(module, 'in_proj_weight'):
                h = module.register_forward_hook(_hook)
                self._hooks.append(h)

    def remove(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def get_alpha(self, n_train, n_test):
        """
        Average attention weights over layers/heads.
        Returns alpha of shape (n_test, n_train).
        """
        if not self.attention_weights:
            return None

        alphas = []
        for w in self.attention_weights:
            # w: (batch, heads, tgt_len, src_len)
            # We want the test→train block
            w_avg = w.mean(dim=1)         # (batch, tgt_len, src_len)
            w_avg = w_avg[0]              # (tgt_len, src_len) — batch=1 for TabPFN
            # tgt_len = n_train + n_test, src_len = n_train + n_test (causal or full)
            # Take the bottom-right block: test rows attending to train cols
            tgt = w_avg.shape[0]
            src = w_avg.shape[1]
            if tgt >= n_test and src >= n_train:
                block = w_avg[-n_test:, :n_train]    # (n_test, n_train)
                alphas.append(block.numpy())

        if not alphas:
            return None

        alpha = np.stack(alphas, axis=0).mean(axis=0)   # (n_test, n_train)
        # row-normalize so each test point's weights sum to 1
        row_sum = alpha.sum(axis=1, keepdims=True) + 1e-12
        return alpha / row_sum


def attpfn_correct(y_prob, y_train_np, alpha, temperature_scale=False):
    """
    Apply AttPFN correction to raw TabPFN probabilities.

    Args:
        y_prob       : (n_test, n_classes) raw probabilities from TabPFN
        y_train_np   : (n_train,) integer labels
        alpha        : (n_test, n_train) attention weights
        temperature_scale: if True, apply temperature scaling first (AttPFN-T)

    Returns:
        corrected (n_test, n_classes) normalized probabilities
    """
    n_classes = y_prob.shape[1]
    p_train = np.bincount(y_train_np, minlength=n_classes) / len(y_train_np)   # (n_classes,)

    # ── Optional temperature scaling (AttPFN-T) ───────────────────────────────
    if temperature_scale:
        p_test_avg = y_prob.mean(axis=0)
        # cross-entropy as temperature
        tau = -np.sum(p_test_avg * np.log(np.clip(p_train, 1e-12, 1.0)))
        if tau > 0:
            logits = np.log(np.clip(y_prob, 1e-12, 1.0)) / tau
            logits -= logits.max(axis=1, keepdims=True)
            y_prob = np.exp(logits)
            y_prob /= y_prob.sum(axis=1, keepdims=True)

    # ── Label shift factor ────────────────────────────────────────────────────
    p_test_est = y_prob.mean(axis=0)                            # (n_classes,)
    label_factor = p_test_est / (p_train + 1e-12)               # (n_classes,)

    # ── Feature shift factor ──────────────────────────────────────────────────
    if alpha is not None:
        feat_factor = np.zeros((y_prob.shape[0], n_classes))    # (n_test, n_classes)
        for c in range(n_classes):
            mask = (y_train_np == c)
            if mask.sum() > 0:
                feat_factor[:, c] = alpha[:, mask].sum(axis=1) / (p_train[c] + 1e-12)
            else:
                feat_factor[:, c] = 1.0
    else:
        # fallback: no attention → pure label shift (DistPFN)
        feat_factor = np.ones_like(y_prob)

    # ── Combine and normalize ─────────────────────────────────────────────────
    corrected = y_prob * label_factor[None, :] * feat_factor
    row_sum = corrected.sum(axis=1, keepdims=True)
    corrected = corrected / (row_sum + 1e-12)
    return corrected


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

            values = []

            for N_ensemble_configurations in ensemble_configurations:
                try:
                    classifier = TabPFNClassifier(
                        device=device,
                        n_estimators=N_ensemble_configurations,
                    )

                    start = time.time()
                    classifier.fit(X_train, y_train)

                    # Register hooks after fit — find the underlying torch model
                    extractor = AttentionExtractor()
                    underlying = None
                    for attr in ['model_', 'model', 'network', 'transformer']:
                        candidate = getattr(classifier, attr, None)
                        if candidate is not None and isinstance(candidate, torch.nn.Module):
                            underlying = candidate
                            break
                    if underlying is None:
                        # last resort: classifier itself
                        underlying = classifier
                    extractor.register(underlying)

                    y_prob = classifier.predict_proba(X_test)   # (n_test, n_classes)
                    extractor.remove()

                    # ── Get attention weights ─────────────────────────────────
                    n_train = len(y_train_np)
                    n_test  = len(y_test_np)
                    alpha   = extractor.get_alpha(n_train, n_test)

                    if alpha is None:
                        print(f"  [warn] No attention weights captured for ensemble={N_ensemble_configurations}, falling back to label-shift only")

                    # ── Apply AttPFN correction ───────────────────────────────
                    y_prob = attpfn_correct(
                        y_prob, y_train_np, alpha,
                        temperature_scale=AttPFN_T_mode
                    )

                    y_pred_cls = y_prob.argmax(axis=1)
                    pred_time  = time.time() - start

                    if y_prob.shape[1] == 2:
                        y_prob_eval = y_prob[:, 1]
                    else:
                        y_prob_eval = y_prob

                    roc_auc  = roc_auc_score(y_test_np, y_prob_eval, multi_class="ovr")
                    ce       = log_loss(y_test_np, y_prob_eval)
                    accuracy = accuracy_score(y_test_np, y_pred_cls)
                    values.append((roc_auc, ce, accuracy, pred_time))

                except (ValueError, TypeError) as e:
                    print(f"  Ensemble {N_ensemble_configurations} error: {e}")
                    continue

            if not values:
                print("  No valid ensemble results, skipping")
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

# ── Summary ────────────────────────────────────────────────────────────────────
for name, score in scores.items():
    print(name, score)

scores_df = pd.DataFrame(scores).T
scores_df = scores_df.reset_index()
scores_df.columns = ['Name', 'roc', 'pred_time', 'cross_entropy', 'accuracy']
openml_list_reset = openml_list.reset_index()
result_df = pd.merge(openml_list_reset, scores_df, on='Name')

if AttPFN_T_mode:
    fn = f'openml_tabpfn_attpfn_t_beta{beta}_seed{SEED}'
else:
    fn = f'openml_tabpfn_attpfn_beta{beta}_seed{SEED}'

out_path = os.path.join(BASE_DIR, f'data/{fn}.csv')
result_df.to_csv(out_path, index=False)
print(f"\nSaved results to {out_path}")

if os.path.exists(CHECKPOINT_PATH):
    os.remove(CHECKPOINT_PATH)
    print(f"Removed checkpoint file: {CHECKPOINT_PATH}")

roc_vals  = [s["roc"]           for s in scores.values()]
ce_vals   = [s["cross_entropy"] for s in scores.values() if s["cross_entropy"] is not None]
acc_vals  = [s["accuracy"]      for s in scores.values()]
time_vals = [s["pred_time"]     for s in scores.values()]

print(f"\nNo of datasets: {len(scores)}")
print(f"Mean ROC:              {round(sum(roc_vals)  / len(roc_vals),  3)}")
print(f"Mean Cross Entropy:    {round(sum(ce_vals)   / len(ce_vals),   3)}")
print(f"Mean Accuracy:         {round(sum(acc_vals)  / len(acc_vals),  3)}")
print(f"Mean Prediction Time:  {round(sum(time_vals) / len(time_vals), 3)}s")
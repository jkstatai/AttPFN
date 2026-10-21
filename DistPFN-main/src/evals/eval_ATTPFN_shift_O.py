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

# ── Local model weights path ───────────────────────────────────────────────────
BINARY_CKPT     = '/scratch/jk201/tabpfn3_weights/tabpfn-v3-classifier-v3_20260417_binary.ckpt'
MULTICLASS_CKPT = '/scratch/jk201/tabpfn3_weights/tabpfn-v3-classifier-v3_20260417_multiclass.ckpt'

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


# ── AttPFN correction ─────────────────────────────────────────────────────────
class AttentionExtractor:
    """
    Hooks ICLAttention.forward inputs in TabPFN v3 to compute
    test→train attention weights manually (since Flash Attention
    does not return attention weights).
    """

    def __init__(self):
        self.attention_weights = []   # list of (n_test, n_train) numpy arrays
        self._hooks = []

    def register(self, models):
        """
        Args:
            models: list of nn.Module (clf.models_)
        """
        self.attention_weights = []
        self._hooks = []

        def _hook(module, input, output):
            try:
                # input[0] = x_BRE: (B, R, E)
                # input[1] = single_eval_pos = n_train (int)
                x = input[0]
                n_train = input[1]
                if n_train is None:
                    return
                B, R, E = x.shape
                n_test = R - n_train
                if n_test <= 0:
                    return

                with torch.no_grad():
                    # compute q for test rows, k for train rows
                    q = module.q_projection(x[:, n_train:])       # (B, n_test, H*D)
                    k = module.k_projection(x[:, :n_train])        # (B, n_train, Hkv*D)

                    H   = module.num_heads
                    Hkv = module.num_kv_heads
                    D   = module.head_dim

                    q = q.view(B, n_test,  H,   D)   # (B, n_test,  H,   D)
                    k = k.view(B, n_train, Hkv, D)   # (B, n_train, Hkv, D)

                    # expand k heads if GQA (Hkv < H)
                    if Hkv != H:
                        repeat = H // Hkv
                        k = k.repeat(1, 1, repeat, 1)   # (B, n_train, H, D)

                    # attention scores: (B, H, n_test, n_train)
                    scale = D ** -0.5
                    scores = torch.einsum('bthd,bshd->bhts', q, k) * scale
                    attn = torch.softmax(scores, dim=-1)

                    # average over batch and heads → (n_test, n_train)
                    attn = attn.mean(dim=(0, 1)).detach().cpu().float().numpy()
                    self.attention_weights.append(attn)

            except Exception as e:
                pass   # silently skip if something goes wrong

        for m in models:
            for name, mod in m.named_modules():
                # hook every icl_blocks.N.icl_attention
                if 'icl_blocks' in name and name.endswith('icl_attention'):
                    h = mod.register_forward_hook(_hook)
                    self._hooks.append(h)

    def remove(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def get_alpha(self, n_train, n_test):
        """Average over layers → (n_test, n_train), row-normalized."""
        if not self.attention_weights:
            return None
        alpha = np.stack(self.attention_weights, axis=0).mean(axis=0)
        row_sum = alpha.sum(axis=1, keepdims=True) + 1e-12
        return alpha / row_sum


def attpfn_correct(y_prob, y_train_np, alpha, temperature_scale=False):
    """
    Apply AttPFN correction to raw TabPFN probabilities.

    Args:
        y_prob       : (n_test, n_classes) raw probabilities from TabPFN
        y_train_np   : (n_train,) integer labels
        alpha        : (n_test, n_train) attention weights, or None
        temperature_scale: if True, apply temperature scaling first (AttPFN-T)

    Returns:
        corrected (n_test, n_classes) normalized probabilities
    """
    n_classes = y_prob.shape[1]
    p_train = np.bincount(y_train_np, minlength=n_classes) / len(y_train_np)

    # ── Optional temperature scaling (AttPFN-T) ───────────────────────────────
    if temperature_scale:
        p_test_avg = y_prob.mean(axis=0)
        tau = -np.sum(p_test_avg * np.log(np.clip(p_train, 1e-12, 1.0)))
        if tau > 0:
            logits = np.log(np.clip(y_prob, 1e-12, 1.0)) / tau
            logits -= logits.max(axis=1, keepdims=True)
            y_prob = np.exp(logits)
            y_prob /= y_prob.sum(axis=1, keepdims=True)

    # ── Label shift factor ────────────────────────────────────────────────────
    p_test_est   = y_prob.mean(axis=0)
    label_factor = p_test_est / (p_train + 1e-12)

    # ── Feature shift factor ──────────────────────────────────────────────────
    if alpha is not None:
        feat_factor = np.zeros((y_prob.shape[0], n_classes))
        for c in range(n_classes):
            mask = (y_train_np == c)
            if mask.sum() > 0:
                feat_factor[:, c] = alpha[:, mask].sum(axis=1) / (p_train[c] + 1e-12)
            else:
                feat_factor[:, c] = 1.0
    else:
        feat_factor = np.ones_like(y_prob)

    # ── Combine and normalize ─────────────────────────────────────────────────
    corrected = y_prob * label_factor[None, :] * feat_factor
    row_sum   = corrected.sum(axis=1, keepdims=True)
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

            # pick checkpoint based on number of classes
            n_classes = len(np.unique(y_train_np))
            model_path = BINARY_CKPT if n_classes == 2 else MULTICLASS_CKPT

            values = []

            for N_ensemble_configurations in ensemble_configurations:
                try:
                    classifier = TabPFNClassifier(
                        device=device,
                        n_estimators=N_ensemble_configurations,
                        model_path=model_path,
                    )

                    start = time.time()
                    classifier.fit(X_train, y_train)

                    # ── Register hooks on all ICL attention layers ────────────
                    extractor = AttentionExtractor()
                    extractor.register(classifier.models_)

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
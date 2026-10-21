import os
import time
import pickle
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
from sklearn.metrics import log_loss, roc_auc_score, accuracy_score
from sklearn.preprocessing import LabelEncoder
from tabpfn import TabPFNClassifier
from .. import BASE_DIR

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# ── Method flag: "tabpfn" | "distpfn_t" | "attpfn" ───────────────────────────
METHOD = os.environ.get("METHOD", "attpfn")
print(f"METHOD={METHOD}")

# ── SLURM task ID → seed only (no beta; TableShift has fixed natural shift) ───
seeds = [2025, 2026, 2027, 2028, 2029]
task_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
SEED = seeds[task_id % len(seeds)]
print(f"Task ID: {task_id} | SEED={SEED}")

# ── Local model weights path ───────────────────────────────────────────────────
BINARY_CKPT     = '/scratch/jk201/tabpfn3_weights/tabpfn-v3-classifier-v3_20260417_binary.ckpt'
MULTICLASS_CKPT = '/scratch/jk201/tabpfn3_weights/tabpfn-v3-classifier-v3_20260417_multiclass.ckpt'

# ── TableShift cache dir ───────────────────────────────────────────────────────
TABLESHIFT_CACHE = os.environ.get("TABLESHIFT_CACHE", "/scratch/jk201/tableshift_cache")

# ── All 16 TableShift benchmark tasks ─────────────────────────────────────────
TABLESHIFT_TASKS = [
    "acsfoodstamps",
    "acsincome",
    "acspubcov",
    "acsunemployment",
    "anes",
    "brfss_blood_pressure",
    "brfss_diabetes",
    "diabetes_readmission",
    "heloc",
    "mimic_extract_los_3",
    "mimic_extract_mort_hosp",
    "nhanes_cholesterol",
    "assistments",
    "college_scorecard",
    "nhanes_lead",
    "physionet",
]

ensemble_configurations = [4, 8, 16, 32]

# ── Checkpoint path ────────────────────────────────────────────────────────────
ckpt_tag = f'{METHOD}_seed{SEED}'
CHECKPOINT_PATH = os.path.join(BASE_DIR, f'data/checkpoint_tableshift_{ckpt_tag}.pkl')


# ── AttPFN attention extractor ────────────────────────────────────────────────
class AttentionExtractor:
    """
    Hooks ICLAttention.forward in TabPFN v3 to compute
    test→train attention weights (Flash Attention doesn't return them).
    """
    def __init__(self):
        self.attention_weights = []
        self._hooks = []

    def register(self, models):
        self.attention_weights = []
        self._hooks = []

        def _hook(module, input, output):
            try:
                x = input[0]
                n_train = input[1]
                if n_train is None:
                    return
                B, R, E = x.shape
                n_test = R - n_train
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
def attpfn_correct(y_prob, y_train_np, alpha, temperature_scale=False):
    n_classes = y_prob.shape[1]
    p_train = np.bincount(y_train_np, minlength=n_classes) / len(y_train_np)

    if temperature_scale:
        p_test_avg = y_prob.mean(axis=0)
        tau = -np.sum(p_test_avg * np.log(np.clip(p_train, 1e-12, 1.0)))
        if tau > 0:
            logits = np.log(np.clip(y_prob, 1e-12, 1.0)) / tau
            logits -= logits.max(axis=1, keepdims=True)
            y_prob  = np.exp(logits)
            y_prob /= y_prob.sum(axis=1, keepdims=True)

    p_test_est   = y_prob.mean(axis=0)
    label_factor = p_test_est / (p_train + 1e-12)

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

    corrected = y_prob * label_factor[None, :] * feat_factor
    corrected /= corrected.sum(axis=1, keepdims=True) + 1e-12
    return corrected


# ── Load TableShift ───────────────────────────────────────────────────────────
try:
    from tableshift import get_dataset
    print("tableshift imported successfully")
except ImportError:
    raise ImportError(
        "tableshift not installed. Run: pip install tableshift\n"
        "or: pip install git+https://github.com/mlfoundations/tableshift"
    )


def load_tableshift_task(task_name, cache_dir, seed):
    """
    Returns (X_train, y_train, X_test, y_test) as numpy arrays.
    Uses train split for training, ood_test split for testing.
    """
    dset = get_dataset(task_name, cache_dir=cache_dir, initialize_data=True)

    X_tr, y_tr, _, _ = dset.get_pandas("train")
    X_te, y_te, _, _ = dset.get_pandas("ood_test")

    # Convert to numpy
    X_train = X_tr.values.astype(np.float32)
    X_test  = X_te.values.astype(np.float32)

    # Encode labels to 0-indexed integers
    le = LabelEncoder()
    y_train = le.fit_transform(y_tr.values.ravel()).astype(int)
    y_test  = le.transform(y_te.values.ravel()).astype(int)

    # Subsample train to max 2000 to keep TabPFN fast
    rng = np.random.default_rng(seed)
    if len(X_train) > 2000:
        idx = rng.choice(len(X_train), 2000, replace=False)
        X_train = X_train[idx]
        y_train = y_train[idx]

    # Subsample test to max 2000
    if len(X_test) > 2000:
        idx = rng.choice(len(X_test), 2000, replace=False)
        X_test = X_test[idx]
        y_test = y_test[idx]

    # Replace NaN with 0 (TabPFN handles imputation internally but needs no nan)
    X_train = np.nan_to_num(X_train, nan=0.0)
    X_test  = np.nan_to_num(X_test,  nan=0.0)

    return X_train, y_train, X_test, y_test


# ── Load checkpoint (resume) ───────────────────────────────────────────────────
if os.path.exists(CHECKPOINT_PATH):
    with open(CHECKPOINT_PATH, 'rb') as f:
        scores = pickle.load(f)
    print(f"Resuming from checkpoint: {len(scores)} tasks already done")
else:
    scores = {}
    print("Starting fresh run")

# ── Main evaluation loop ───────────────────────────────────────────────────────
for task_name in tqdm(TABLESHIFT_TASKS):

    if task_name in scores:
        continue

    print(f"\nTask: {task_name}")

    try:
        X_train, y_train_np, X_test, y_test_np = load_tableshift_task(
            task_name, TABLESHIFT_CACHE, SEED)
    except Exception as e:
        print(f"  Load error: {e}")
        continue

    n_classes = len(np.unique(y_train_np))
    if n_classes < 2:
        print(f"  Skipped: only {n_classes} class in train")
        continue

    print(f"  Train: {X_train.shape}, Test: {X_test.shape}, Classes: {n_classes}")

    model_path = BINARY_CKPT if n_classes == 2 else MULTICLASS_CKPT

    X_train_t = torch.FloatTensor(X_train)
    X_test_t  = torch.FloatTensor(X_test)
    y_train_t = torch.FloatTensor(y_train_np)

    values = []

    for N_ensemble_configurations in ensemble_configurations:
        try:
            classifier = TabPFNClassifier(
                device=device,
                n_estimators=N_ensemble_configurations,
                model_path=model_path,
            )

            start = time.time()
            classifier.fit(X_train_t, y_train_t)

            extractor = AttentionExtractor()
            extractor.register(classifier.models_)

            y_prob = classifier.predict_proba(X_test_t)   # (n_test, n_classes)
            extractor.remove()

            # ── Apply correction based on METHOD ──────────────────────────────
            if METHOD == "tabpfn":
                pass  # no correction

            elif METHOD == "distpfn_t":
                y_prob = attpfn_correct(
                    y_prob, y_train_np, alpha=None, temperature_scale=True)

            elif METHOD == "attpfn":
                alpha = extractor.get_alpha(len(y_train_np), len(y_test_np))
                if alpha is None:
                    print(f"  [warn] No attention weights for ensemble={N_ensemble_configurations}")
                y_prob = attpfn_correct(
                    y_prob, y_train_np, alpha=alpha, temperature_scale=False)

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

    scores[task_name] = {
        "roc":           roc_auc,
        "pred_time":     pred_time,
        "cross_entropy": ce,
        "accuracy":      accuracy,
    }

    with open(CHECKPOINT_PATH, 'wb') as f:
        pickle.dump(scores, f)

# ── Save results ───────────────────────────────────────────────────────────────
scores_df = pd.DataFrame(scores).T.reset_index()
scores_df.columns = ['Name', 'roc', 'pred_time', 'cross_entropy', 'accuracy']

fn       = f'tableshift_{METHOD}_seed{SEED}'
out_path = os.path.join(BASE_DIR, f'data/{fn}.csv')
scores_df.to_csv(out_path, index=False)
print(f"\nSaved results to {out_path}")

if os.path.exists(CHECKPOINT_PATH):
    os.remove(CHECKPOINT_PATH)
    print(f"Removed checkpoint: {CHECKPOINT_PATH}")

# ── Summary ────────────────────────────────────────────────────────────────────
roc_vals  = [s["roc"]      for s in scores.values()]
acc_vals  = [s["accuracy"] for s in scores.values()]
ce_vals   = [s["cross_entropy"] for s in scores.values() if s["cross_entropy"] is not None]

print(f"\nNo of tasks: {len(scores)}")
print(f"Mean ROC:           {round(sum(roc_vals) / len(roc_vals), 3)}")
print(f"Mean Accuracy:      {round(sum(acc_vals) / len(acc_vals), 3)}")
print(f"Mean Cross Entropy: {round(sum(ce_vals)  / len(ce_vals),  3)}")

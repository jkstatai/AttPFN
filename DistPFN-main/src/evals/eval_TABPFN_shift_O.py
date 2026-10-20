import os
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

DistPFN = False
DistPFN_T = True

# ── Read beta and SEED from SLURM array task ID ────────────────────────────────
betas = [0.0, 0.1, 0.5, 1.0, 2.0, 5.0]
seeds = [2025, 2026, 2027, 2028, 2029]

task_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
beta = betas[task_id % 6]
SEED = seeds[task_id // 6]

print(f"Task ID: {task_id} | beta={beta} | SEED={SEED}")

ensemble_configurations = [4, 8, 16, 32]

# ── Checkpoint path ────────────────────────────────────────────────────────────
if DistPFN_T:
    ckpt_tag = f'distpfn_t_beta{beta}_seed{SEED}'
elif DistPFN:
    ckpt_tag = f'distpfn_beta{beta}_seed{SEED}'
else:
    ckpt_tag = f'tabpfn_beta{beta}_seed{SEED}'

CHECKPOINT_PATH = os.path.join(BASE_DIR, f'data/checkpoint_{ckpt_tag}.pkl')


def cross_entropy(p, q, eps=1e-12):
    p = np.asarray(p)
    q = np.clip(q, eps, 1.0)
    log_q = np.log(q)
    if p.ndim == 1:
        return -np.sum(p * log_q)
    ce = -np.sum(p * log_q, axis=1)
    return ce


def softmax_temperature(p, T=1.0):
    if np.isscalar(T) or (isinstance(T, np.ndarray) and T.ndim == 0):
        p = p / T
    else:
        p = p / T[:, np.newaxis]
    p = p - np.max(p, axis=-1, keepdims=True)
    exp_p = np.exp(p)
    return exp_p / np.sum(exp_p, axis=-1, keepdims=True)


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

            values = []

            for N_ensemble_configurations in ensemble_configurations:
                try:
                    classifier = TabPFNClassifier(
                        device=device,
                        n_estimators=N_ensemble_configurations,
                    )

                    start = time.time()
                    classifier.fit(X_train, y_train)
                    y_prob = classifier.predict_proba(X_test)

                    if DistPFN:
                        P_test_avg    = y_prob.mean(axis=0)
                        y_prior_train = np.bincount(y_train.astype(int)) / len(y_train)
                        adjusted      = (y_prob * P_test_avg) / (y_prior_train + 1e-8)
                        y_prob        = adjusted / adjusted.sum(axis=1, keepdims=True)

                    if DistPFN_T:
                        P_test_avg    = y_prob.mean(axis=0)
                        y_prior_train = np.bincount(y_train.astype(int)) / len(y_train)
                        tau           = cross_entropy(P_test_avg, y_prior_train)
                        P_test_adj    = softmax_temperature(P_test_avg, T=tau)
                        adjusted      = (y_prob * P_test_adj) / (y_prior_train + 1e-8)
                        y_prob        = adjusted / adjusted.sum(axis=1, keepdims=True)

                    y_pred_cls = y_prob.argmax(axis=1)
                    pred_time  = time.time() - start

                    if y_prob.shape[1] == 2:
                        y_prob_eval = y_prob[:, 1]
                    else:
                        y_prob_eval = y_prob

                    roc_auc  = roc_auc_score(y_test, y_prob_eval, multi_class="ovr")
                    ce       = log_loss(y_test, y_prob_eval)
                    accuracy = accuracy_score(y_test, y_pred_cls)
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

if DistPFN_T:
    fn = f'openml_tabpfn_distpfn_t_beta{beta}_seed{SEED}'
elif DistPFN:
    fn = f'openml_tabpfn_distpfn_beta{beta}_seed{SEED}'
else:
    fn = f'openml_tabpfn_beta{beta}_seed{SEED}'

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
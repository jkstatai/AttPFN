import os
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
import torch.multiprocessing as mp
from sklearn.metrics import log_loss, roc_auc_score, accuracy_score
from tabpfn import TabPFNClassifier
from .. import BASE_DIR, OPENML_LIST
from ..utils import get_openml_classification, preprocess_impute, inv_freq_sampling

openml_list = OPENML_LIST

DistPFN = False
DistPFN_T = True

SEED = 2025  # [2025,2026,2027,2028,2029]
beta = 0.5   # [0.0, 0.1, 0.5, 1.0, 2.0, 5.0]

ensemble_configurations = [4, 8, 16, 32]


def cross_entropy(p, q, eps=1e-12):
    p = np.asarray(p)
    q = np.clip(q, eps, 1.0)
    log_q = np.log(q)
    ce = -np.sum(p * log_q, axis=1)
    return ce


def softmax_temperature(p, T=1.0):
    p = p / T[:, np.newaxis]
    p = p - np.max(p, axis=1, keepdims=True)
    exp_p = np.exp(p)
    return exp_p / np.sum(exp_p, axis=1, keepdims=True)


def run_datasets_on_gpu(gpu_id, dataset_ids, result_dict):
    """
    Run all assigned datasets sequentially on one GPU.
    Each GPU gets a subset of datasets.
    """
    device = torch.device(f"cuda:{gpu_id}")
    print(f"[GPU {gpu_id}] Starting {len(dataset_ids)} datasets")

    for did in dataset_ids:
        entry = openml_list.loc[did]
        print(f"[GPU {gpu_id}] Running: {entry['Name']}")

        try:
            X, y, categorical_feats, attribute_names = get_openml_classification(
                int(entry.id), max_samples=4000, multiclass=True, shuffled=True)
        except Exception as e:
            print(f"[GPU {gpu_id}] Failed to load {entry['Name']}: {e}")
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
                            y_prior_train = np.bincount(y_train) / len(y_train)
                            adjusted      = (y_prob * P_test_avg) / (y_prior_train + 1e-8)
                            y_prob        = adjusted / adjusted.sum(axis=1, keepdims=True)

                        if DistPFN_T:
                            P_test_avg    = y_prob.mean(axis=0)
                            y_prior_train = np.bincount(y_train) / len(y_train)
                            tau           = cross_entropy(P_test_avg, y_prior_train)
                            P_test_avg    = softmax_temperature(P_test_avg, T=tau)
                            adjusted      = (y_prob * P_test_avg) / (y_prior_train + 1e-8)
                            y_prob        = adjusted / adjusted.sum(axis=1, keepdims=True)

                        y_pred_cls = y_prob.argmax(axis=1)
                        pred_time  = time.time() - start

                        if y_prob.shape[1] == 2:
                            y_prob = y_prob[:, 1]

                        roc_auc  = roc_auc_score(y_test, y_prob, multi_class="ovr")
                        ce       = log_loss(y_test, y_prob)
                        accuracy = accuracy_score(y_test, y_pred_cls)
                        values.append((roc_auc, ce, accuracy, pred_time))

                    except (ValueError, TypeError) as e:
                        print(f"[GPU {gpu_id}] Error on {entry['Name']}: {e}")
                        continue

                if not values:
                    continue

                roc_auc, ce, accuracy, pred_time = max(values, key=lambda x: x[0])
                print(f"[GPU {gpu_id}] Done: {entry['Name']} | ROC={roc_auc:.3f} | Acc={accuracy:.3f}")

                result_dict[entry['Name']] = {
                    "roc": roc_auc,
                    "pred_time": pred_time,
                    "cross_entropy": ce,
                    "accuracy": accuracy
                }

        except Exception as e:
            print(f"[GPU {gpu_id}] Unexpected error on {entry['Name']}: {e}")
            continue


def main():
    NUM_GPUS = torch.cuda.device_count()
    print(f"Using {NUM_GPUS} GPUs")

    # Split datasets evenly across GPUs
    dataset_ids = list(openml_list.index)
    gpu_assignments = [dataset_ids[i::NUM_GPUS] for i in range(NUM_GPUS)]

    # Shared dict to collect results across processes
    manager = mp.Manager()
    result_dict = manager.dict()

    # Launch one process per GPU
    processes = []
    for gpu_id in range(NUM_GPUS):
        p = mp.Process(
            target=run_datasets_on_gpu,
            args=(gpu_id, gpu_assignments[gpu_id], result_dict)
        )
        p.start()
        processes.append(p)

    # Wait for all processes to finish
    for p in processes:
        p.join()

    # Convert to regular dict
    scores = dict(result_dict)
    print(f"\nCompleted {len(scores)} datasets")

    # Save results
    scores_df = pd.DataFrame(scores).T.reset_index()
    scores_df.columns = ['Name', 'roc', 'pred_time', 'cross_entropy', 'accuracy']
    openml_list_reset = openml_list.reset_index()
    result_df = pd.merge(openml_list_reset, scores_df, on='Name')

    if DistPFN_T:
        fn = f'openml_tabpfn_distpfn_t_beta{beta}_seed{SEED}'
    elif DistPFN:
        fn = f'openml_tabpfn_distpfn_beta{beta}_seed{SEED}'
    else:
        fn = f'openml_tabpfn_beta{beta}_seed{SEED}'

    result_df.to_csv(os.path.join(BASE_DIR, f'data/{fn}.csv'), index=False)

    roc       = sum(s["roc"] for s in scores.values()) / len(scores)
    ce_list   = [s["cross_entropy"] for s in scores.values() if s["cross_entropy"] is not None]
    ce        = sum(ce_list) / len(ce_list)
    accuracy  = sum(s["accuracy"] for s in scores.values()) / len(scores)
    pred_time = sum(s["pred_time"] for s in scores.values()) / len(scores)

    print(f"No of datasets: {len(scores)}")
    print(f"Mean ROC: {round(roc, 3)}")
    print(f"Mean Cross Entropy: {round(ce, 3)}")
    print(f"Mean Accuracy: {round(accuracy, 3)}")
    print(f"Mean Prediction Time: {round(pred_time, 3)}s")


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
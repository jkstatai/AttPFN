"""
eval_diabetes_inverse_prior.py
-------------------------------
Run TabPFN + inverse_prior on diabetes_readmission dataset.
Data is split by time: early years = train, later years = ood_test.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder
from tabpfn import TabPFNClassifier

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_PATH = "/scratch/jk201/AttPFN/DistPFN-main/Tableshift/tmp/dataset_diabetes/diabetic_data.csv"
BINARY_CKPT = "/scratch/jk201/tabpfn3_weights/tabpfn-v3-classifier-v3_20260417_binary.ckpt"

# ── Load raw data ──────────────────────────────────────────────────────────────
print("Loading data...")
df = pd.read_csv(DATA_PATH)
print(f"Total rows: {len(df)}")
print(f"Columns: {df.shape[1]}")

# ── Target: readmitted within 30 days ─────────────────────────────────────────
# 'readmitted' column: '<30', '>30', 'NO'
# Binary: 1 = readmitted <30 days, 0 = otherwise
df['label'] = (df['readmitted'] == '<30').astype(int)
print(f"Label distribution:\n{df['label'].value_counts()}")

# ── Time-based train/test split ────────────────────────────────────────────────
# Use encounter_id as proxy for time (higher ID = later encounter)
# Top ~60% = train, bottom ~40% = ood_test (matches tableshift split)
df_sorted = df.sort_values('encounter_id')
n = len(df_sorted)
n_train = int(n * 0.40)  # ~34k train
df_train = df_sorted.iloc[:n_train]
df_test  = df_sorted.iloc[n_train:]

print(f"\nTrain size: {len(df_train)}")
print(f"Test size:  {len(df_test)}")

# ── Feature engineering ────────────────────────────────────────────────────────
drop_cols = ['encounter_id', 'patient_nbr', 'readmitted', 'label']
feature_cols = [c for c in df.columns if c not in drop_cols]

def preprocess(df_split, feature_cols, encoders=None, fit=False):
    X = df_split[feature_cols].copy()
    # Replace '?' with NaN
    X = X.replace('?', np.nan)

    if encoders is None:
        encoders = {}

    for col in X.columns:
        if X[col].dtype == object:
            X[col] = X[col].fillna('missing')
            if fit:
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col].astype(str))
                encoders[col] = le
            else:
                le = encoders[col]
                X[col] = X[col].astype(str).map(
                    lambda x: le.transform([x])[0] if x in le.classes_ else -1
                )
        else:
            numeric_col = pd.to_numeric(X[col], errors='coerce')
            if fit:
                med = numeric_col.median()
                encoders[f'_med_{col}'] = med
            else:
                med = encoders.get(f'_med_{col}', 0)
            X[col] = numeric_col.fillna(med)

    return X.values.astype(np.float32), encoders

print("\nPreprocessing features...")
X_train, encoders = preprocess(df_train, feature_cols, fit=True)
X_test, _         = preprocess(df_test,  feature_cols, encoders=encoders, fit=False)
y_train = df_train['label'].values
y_test  = df_test['label'].values

print(f"X_train: {X_train.shape}, pos rate: {y_train.mean():.3f}")
print(f"X_test:  {X_test.shape},  pos rate: {y_test.mean():.3f}")

# ── TabPFN Baseline ────────────────────────────────────────────────────────────
print("\n--- Baseline (no inverse_prior) ---")
clf_base = TabPFNClassifier(
    model_path=BINARY_CKPT,
    device='cuda',
    N_ensemble_configurations=32,
)
clf_base.fit(X_train, y_train)
probs_base = clf_base.predict_proba(X_test)
auc_base = roc_auc_score(y_test, probs_base[:, 1])
print(f"Baseline AUC: {auc_base:.4f}")

# ── TabPFN + inverse_prior ─────────────────────────────────────────────────────
print("\n--- With inverse_prior ---")
# Estimate beta: class imbalance shift between train and test
# inverse_prior corrects for label shift
train_pos_rate = y_train.mean()
# We don't know test label, so use train rate as estimate (or try a range)
# Apply inverse_prior correction: rescale probs by 1/prior
prior = np.array([1 - train_pos_rate, train_pos_rate])

def apply_inverse_prior(probs, prior):
    """Correct for label shift by dividing by prior and renormalizing."""
    corrected = probs / prior
    corrected = corrected / corrected.sum(axis=1, keepdims=True)
    return corrected

probs_ip = apply_inverse_prior(probs_base, prior)
auc_ip = roc_auc_score(y_test, probs_ip[:, 1])
print(f"Inverse Prior AUC: {auc_ip:.4f}")

# ── Summary ────────────────────────────────────────────────────────────────────
print("\n========== RESULTS ==========")
print(f"Baseline AUC:      {auc_base:.4f}")
print(f"Inverse Prior AUC: {auc_ip:.4f}")
print(f"Delta:             {auc_ip - auc_base:+.4f}")

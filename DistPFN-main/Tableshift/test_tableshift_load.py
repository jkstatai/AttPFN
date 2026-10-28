"""
test_tableshift_load.py
-----------------------
Test loading Tableshift datasets.
Run this on the cluster to verify tableshift is installed and data loads correctly.

Usage:
    python test_tableshift_load.py
"""

from tableshift import get_dataset

DATASETS = [
    "nhanes_lead",          # Childhood Lead (~27k rows)
    "diabetes_readmission", # Hospital Readmission (~99k rows)
    "brfss_diabetes",       # Diabetes (~1.4M rows)
    "acsincome",            # Income (~1.7M rows)
    "acspubcov",            # Public Health Insurance
    "physionet",            # Sepsis
]

for name in DATASETS:
    print(f"\n{'='*50}")
    print(f"Loading: {name}")
    try:
        dset = get_dataset(name)
        X_train, y_train, _, _ = dset.get_pandas("train")
        X_test,  y_test,  _, _ = dset.get_pandas("ood_test")
        print(f"  X_train: {X_train.shape}")
        print(f"  X_test:  {X_test.shape}")
        print(f"  y_train unique: {sorted(y_train.unique())}")
    except Exception as e:
        print(f"  ERROR: {e}")

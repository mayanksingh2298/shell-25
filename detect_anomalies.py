#!/usr/bin/env python
"""
Detect anomalies in train.csv
 • Hard-rule checks (fractions, NaNs, duplicates)
 • PyOD ensemble (IsolationForest + HBOS + KNN)

Run:  python detect_anomalies_pyod.py
"""
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

# PyOD detectors
from pyod.models.iforest import IForest
from pyod.models.hbos import HBOS
from pyod.models.knn import KNN
from sklearn.preprocessing import StandardScaler
from scipy.stats import scoreatpercentile

# ----------------- load -----------------

def get_anomaly_indices(df):
    feature_cols = df.columns[:55]
    blend_cols   = [c for c in df.columns if c.startswith("BlendProperty")]
    extra_cols   = [c for c in df.columns
                    if c.startswith(("wmean_", "wvar_", "spread_"))]
    all_cols     = list(feature_cols) + (extra_cols)

    print(f" rows={len(df)}  all_cols_with_blend={len(all_cols)}")

    # ----------------- RULE-BASED anomalies --------------
    def robust_rules(df):
        frac_cols = [c for c in df.columns if "fraction" in c.lower()]
        # A1 sum of fractions
        bad_sum = np.abs(df[frac_cols].sum(axis=1) - 1) > 1e-8
        for idx in df.index[bad_sum]:
            yield idx, "FractionSum", f"fractions sum to {df.loc[idx, frac_cols].sum():.6f} ≠ 1"

        # A2 out-of-range fractions
        mask = (df[frac_cols] < -1e-12) | (df[frac_cols] > 1+1e-12)
        for idx, col in zip(*np.where(mask)):
            yield df.index[idx], "FractionRange", f"{mask.columns[col]}={df.iat[idx, col]:.4f} out of [0,1]"

        # B NaNs
        for idx in df.index[df.isna().any(axis=1)]:
            cols = df.columns[df.loc[idx].isna()].tolist()
            yield idx, "Missing", f"NaN in {cols}"

        # D duplicate rows (exact feature dup)
        dup = df.duplicated(subset=all_cols, keep=False)
        for idx in df.index[dup]:
            yield idx, "DuplicateRow", "identical feature row appears elsewhere"

    rule_hits = list(robust_rules(df))
    rule_idx  = {idx for idx, *_ in rule_hits}

    # ----------------- PYOD ensemble --------------------
    X = df[all_cols].to_numpy(dtype=float)
    X = StandardScaler().fit_transform(X)     # scale for KNN & iForest

    detectors = [
        ("IForest", IForest(contamination=0.02, random_state=42)),
        ("HBOS",    HBOS(contamination=0.02)),
        ("KNN",     KNN(contamination=0.02, n_neighbors=20)),
    ]

    scores = np.zeros(len(df))
    for name, det in detectors:
        print(f"Fitting {name} …")
        det.fit(X)
        s = det.decision_scores_         # the higher, the more abnormal
        s = (s - s.mean()) / (s.std()+1e-9)   # z-normalise
        scores += s

    scores /= len(detectors)                     # ensemble avg
    thresh = scoreatpercentile(scores, 98)       # top 2 % as anomalies
    pyod_idx = np.where(scores >= thresh)[0]

    # ----------------- merge & report ------------------
    print("\n========= Anomaly Report =========")
    rows_printed = set()

    # 1. rule-based
    for idx, tag, msg in rule_hits:
        print(f"[Rule] Row {idx:4d}  | {tag:<12} | {msg}")
        rows_printed.add(idx)

    # 2. PyOD ensemble (skip rows already listed by rules)
    for idx in pyod_idx:
        if idx in rows_printed:
            continue
        print(f"[PyOD] Row {idx:4d}  | Score={scores[idx]:.2f} | reason: high ensemble outlier score (top 2 %)")
        rows_printed.add(idx)

    print(f"\nTotal anomalies flagged: {len(rows_printed)} "
        f"({len(rule_hits)} from rules, {len(pyod_idx)} from PyOD)")
    
    return [df.index[i] for i in rows_printed]


if __name__ == "__main__":
    CSV = Path("train.csv")
    df  = pd.read_csv(CSV)
    print(f"Loaded {CSV.name}  rows={len(df)}  cols={df.shape[1]}")

    rows_printed = get_anomaly_indices(df)
    print(rows_printed)
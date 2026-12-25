"""
Shared M2 helpers: aspect order/slugs, split loading, D11 tiers, metrics.

Used by scripts/make_splits.py, scripts/baselines_m2.py and the later M2 evaluation, so every
system is scored the same way. Design: docs/SPEC.md §4.5.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
from gdelt_bigquery_scraper import ASPECTS  # noqa: E402  single source for aspect names/order

SPLIT_DIR = os.path.join(REPO, "data/splits")
PRED_DIR = os.path.join(REPO, "data/m2/preds")
METRIC_DIR = os.path.join(REPO, "data/m2/metrics")

ASPECT_NAMES = list(ASPECTS)
SLUGS = ["local", "commodity", "us_econ", "monetary", "china", "safe_haven", "foreign_inv"]
assert len(ASPECT_NAMES) == 7 and ASPECT_NAMES[0].startswith("Local") \
    and ASPECT_NAMES[5].startswith("Safe") and ASPECT_NAMES[6].startswith("Foreign")
SLUG = dict(zip(ASPECT_NAMES, SLUGS))
CLASSES = [0, 1, 2, 3]
CLASS_NAMES = ["ABSTAIN", "POSITIVE", "NEGATIVE", "NEUTRAL"]
MIN_RELIABLE_N = 30  # spec §4.5: cells below this are flagged, not averaged in silently


def load_split(name):
    return pd.read_csv(os.path.join(SPLIT_DIR, f"{name}.csv"), dtype={"id": str})


def tier_mask(df, slug, tier):
    """Rows of `df` scored for head `slug` under `tier`.

    "train": every labelled row (y != -1). For val and test:
    "agree": decided_by == agree (D11-agree); "all": agree + adjudicated (D11-all).
    adjudicated_lowconf and failed rows are never scored (auditor rule 2026-12-06).
    """
    y = df[f"y_{slug}"]
    if tier == "train":
        return (y >= 0).to_numpy()
    dec = df[f"dec_{slug}"]
    keep = ["agree"] if tier == "agree" else ["agree", "adjudicated"]
    return (dec.isin(keep) & (y >= 0)).to_numpy()


def head_metrics(y_true, y_pred):
    """4-class Macro-F1, per-class P/R/F1 with support, and Macro-F1 over reliable classes."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    p, r, f, n = precision_recall_fscore_support(y_true, y_pred, labels=CLASSES, zero_division=0)
    reliable = [c for c in CLASSES if n[c] >= MIN_RELIABLE_N]
    relevant_true = y_true != 0
    relevant_pred = y_pred != 0
    out = {
        "n": int(len(y_true)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=CLASSES, average="macro",
                                   zero_division=0)),
        "macro_f1_reliable": float(np.mean([f[c] for c in reliable])) if reliable else None,
        "flagged_classes": [CLASS_NAMES[c] for c in CLASSES if n[c] < MIN_RELIABLE_N],
        "per_class": {CLASS_NAMES[c]: {"p": float(p[c]), "r": float(r[c]), "f1": float(f[c]),
                                       "n": int(n[c])} for c in CLASSES},
        # Which headlines enter the index pool (spec §4.2 step 1).
        "relevance_f1": float(f1_score(relevant_true, relevant_pred, zero_division=0)),
    }
    # Sign of S_{a,n}: POS vs NEG accuracy where both the label and the model say POS or NEG.
    both = np.isin(y_true, [1, 2]) & np.isin(y_pred, [1, 2])
    out["pos_neg_acc"] = float((y_true[both] == y_pred[both]).mean()) if both.any() else None
    out["pos_neg_n"] = int(both.sum())
    return out

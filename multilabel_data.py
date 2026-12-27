"""Official 8-Benchmark OpenML/MULAN Multi-Label Loader (supporting dense & sparse ARFF),
Strictly Inside-Fold Preprocessor, Multi-Label Metrics (Micro/Macro AP, LRAP, Micro-AUC,
Brier, LogLoss, Example-F1), and Exact Angelopoulos et al. (ICLR 2024) Conformal Risk Control
(CRC) provably bounding Expected False Negative Rate FNR <= alpha (alpha in {0.10, 0.05}).
Zero TabPFN v2.5. Strictly uses pathlib.Path(__file__).resolve().parent.
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import csv
import json
import pathlib
import re
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    label_ranking_average_precision_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "datasets"

DATASET_NAMES = [
    "yeast",
    "scene",
    "emotions",
    "image",
    "reuters",
    "birds",
    "slashdot",
    "enron",
]

_CACHE: Dict[str, Tuple[np.ndarray, np.ndarray, List[str]]] = {}


def _parse_arff_dense_or_sparse(text: str) -> Tuple[List[str], List[str], np.ndarray, List[Dict[str, float]]]:
    """Pure-Python ARFF parser supporting dense rows, sparse {idx val, ...} rows, numeric,
    nominal {...}, and string attributes.
    """
    attr_names: List[str] = []
    attr_types: List[str] = []
    data_lines: List[str] = []
    in_data = False
    attr_re = re.compile(r"^@attribute\s+(?:'([^']+)'|\"([^\"]+)\"|(\S+))\s+(.+)$", re.IGNORECASE)

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("%"):
            continue
        if in_data:
            data_lines.append(line)
            continue
        if line.lower().startswith("@data"):
            in_data = True
            continue
        m = attr_re.match(line)
        if m:
            cname = m.group(1) or m.group(2) or m.group(3)
            ctype_raw = m.group(4).strip().lower()
            ctype = "numeric" if ctype_raw.startswith(("numeric", "real", "integer")) else "categorical"
            attr_names.append(cname)
            attr_types.append(ctype)

    n = len(data_lines)
    d = len(attr_names)
    mat = np.zeros((n, d), dtype=np.float64)
    cat_maps: List[Dict[str, float]] = [{} for _ in range(d)]

    def _encode_val(ci: int, tok: str) -> float:
        s = tok.strip().strip("'\"")
        if s in ("?", "", "NA", "na", "nan", "None"):
            return np.nan
        if attr_types[ci] == "numeric":
            return float(s)
        sl = s.lower()
        if sl in ("1", "true", "yes", "1.0"):
            return 1.0
        if sl in ("0", "false", "no", "0.0"):
            return 0.0
        cmap = cat_maps[ci]
        if s not in cmap:
            cmap[s] = float(len(cmap) + 2)
        return cmap[s]

    for r_i, line in enumerate(data_lines):
        if line.startswith("{") and line.endswith("}"):
            inner = line[1:-1].strip()
            if not inner:
                continue
            for item in inner.split(","):
                item = item.strip()
                if not item:
                    continue
                parts = item.split(None, 1)
                ci = int(parts[0])
                mat[r_i, ci] = _encode_val(ci, parts[1])
        else:
            row = next(csv.reader([line], quotechar="'", skipinitialspace=True))
            for ci, tok in enumerate(row[:d]):
                mat[r_i, ci] = _encode_val(ci, tok)

    return attr_names, attr_types, mat, cat_maps


def load_multilabel_dataset(name: str, min_label_pos: int = 15) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Load official OpenML/MULAN multi-label benchmark (X, Y, kept_label_names).
    Retains all official target labels with >= min_label_pos positive instances so every
    5-fold CV split has well-defined positive support for every label.
    """
    if name in _CACHE:
        X, Y, lnames = _CACHE[name]
        return X.copy(), Y.copy(), list(lnames)
    man = json.loads((DATA_DIR / "manifest_multilabel_sha256.json").read_text(encoding="utf-8"))
    info = man["files"][name]
    p = ROOT / info["relative_path"]
    text = p.read_text(encoding="utf-8", errors="ignore")
    cols, _, mat, _ = _parse_arff_dense_or_sparse(text)

    col_lookup = {c: i for i, c in enumerate(cols)}
    col_lookup_lo = {c.lower(): i for i, c in enumerate(cols)}
    t_indices = []
    t_names = []
    for tc in info["target_columns"]:
        if tc in col_lookup:
            t_indices.append(col_lookup[tc])
            t_names.append(tc)
        elif tc.lower() in col_lookup_lo:
            t_indices.append(col_lookup_lo[tc.lower()])
            t_names.append(tc)

    t_set = set(t_indices)
    f_indices = [i for i in range(len(cols)) if i not in t_set]

    X = mat[:, f_indices].astype(np.float64)
    Y_raw = np.nan_to_num(mat[:, t_indices], nan=0.0)
    Y_bin = (Y_raw > 0.5).astype(np.int64)

    # Keep labels with >= min_label_pos positives (and not all-ones)
    n = len(Y_bin)
    pos_counts = Y_bin.sum(axis=0)
    keep_l = [i for i in range(Y_bin.shape[1]) if min_label_pos <= pos_counts[i] <= n - min_label_pos]
    Y = Y_bin[:, keep_l]
    kept_names = [t_names[i] for i in keep_l]
    assert Y.shape[1] >= 5, f"Too few active labels on {name}: {Y.shape[1]}"

    _CACHE[name] = (X, Y, kept_names)
    return X.copy(), Y.copy(), list(kept_names)


class FoldMultiLabelPreprocessor:
    """Strictly inside-fold preprocessor dropping zero-variance features and scaling inputs."""

    def __init__(self):
        self.active_cols_: List[int] = []
        self.medians_: np.ndarray | None = None
        self.scaler_: StandardScaler | None = None

    def fit(self, X: np.ndarray) -> "FoldMultiLabelPreprocessor":
        X = np.asarray(X, dtype=np.float64)
        self.active_cols_ = []
        meds = []
        for j in range(X.shape[1]):
            col = X[:, j]
            fin = np.isfinite(col)
            if int(np.sum(fin)) < 5:
                continue
            med = float(np.median(col[fin]))
            clean = np.where(fin, col, med)
            if float(np.std(clean)) <= 1e-12:
                continue
            self.active_cols_.append(j)
            meds.append(med)
        self.medians_ = np.array(meds, dtype=np.float64)
        Xt = self.transform_tree(X)
        self.scaler_ = StandardScaler().fit(Xt)
        return self

    def transform_tree(self, X: np.ndarray) -> np.ndarray:
        sub = np.asarray(X, dtype=np.float64)[:, self.active_cols_].copy()
        for k in range(sub.shape[1]):
            fin = np.isfinite(sub[:, k])
            sub[:, k] = np.where(fin, sub[:, k], self.medians_[k])
        return sub.astype(np.float32)

    def transform_std(self, X: np.ndarray) -> np.ndarray:
        return np.clip(self.scaler_.transform(self.transform_tree(X)), -10.0, 10.0).astype(np.float32)


# ---------- Exact Multi-Label Ranking, Calibration & Angelopoulos (ICLR 2024) Conformal Risk Control ----------

def compute_multilabel_metrics(Y_true: np.ndarray, P_pred: np.ndarray) -> Dict[str, float]:
    Y = np.asarray(Y_true, dtype=np.int64)
    P = np.clip(np.asarray(P_pred, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    Yhat = (P >= 0.5).astype(np.int64)

    micro_ap = float(average_precision_score(Y.ravel(), P.ravel()))
    micro_auc = float(roc_auc_score(Y.ravel(), P.ravel()))
    aps = []
    for l in range(Y.shape[1]):
        if 0 < int(np.sum(Y[:, l])) < len(Y):
            aps.append(float(average_precision_score(Y[:, l], P[:, l])))
    macro_ap = float(np.mean(aps)) if aps else micro_ap

    nonempty = Y.sum(axis=1) > 0
    lrap = float(label_ranking_average_precision_score(Y[nonempty], P[nonempty])) if np.any(nonempty) else 0.0
    brier = float(np.mean((P - Y) ** 2))
    logloss = float(np.mean(-(Y * np.log(P) + (1 - Y) * np.log(1.0 - P))))
    ex_f1 = float(f1_score(Y, Yhat, average="samples", zero_division=0))
    micro_f1 = float(f1_score(Y, Yhat, average="micro", zero_division=0))
    # Fixed-0.50 FNR on non-empty examples (demonstrates uncalibrated FNR failure vs CRC!)
    if np.any(nonempty):
        tp_05 = np.sum((Yhat[nonempty] == 1) & (Y[nonempty] == 1), axis=1)
        fnr_05 = float(np.mean(1.0 - tp_05 / Y[nonempty].sum(axis=1)))
    else:
        fnr_05 = 0.0

    return {
        "micro_ap": micro_ap,
        "macro_ap": macro_ap,
        "lrap": lrap,
        "micro_auc": micro_auc,
        "brier": brier,
        "logloss": logloss,
        "example_f1_05": ex_f1,
        "micro_f1_05": micro_f1,
        "fixed05_fnr": fnr_05,
    }


def eval_conformal_risk_control_fnr(
    P_cal: np.ndarray,
    Y_cal: np.ndarray,
    P_test: np.ndarray,
    Y_test: np.ndarray,
    alphas: Tuple[float, ...] = (0.10, 0.05),
) -> Dict[str, Dict[str, float]]:
    """Exact Angelopoulos, Bates, Fisch, Lei & Schuster (ICLR 2024) Conformal Risk Control (CRC)
    for Multi-Label Tag Sets:
      C_lambda(x) = { l : P_hat(x, l) >= 1 - lambda },  lambda in [0, 1]
      L_i(lambda) = FNR(C_lambda(x_i), Y_i) = 1 - |C_lambda(x_i) cap Y_i| / |Y_i| in [0, 1]
      lambda_hat = inf { lambda : (sum_{i=1}^{n_cal} L_i(lambda) + 1) / (n_cal + 1) <= alpha }
    Guarantees E[FNR(C_{lambda_hat}(X_test), Y_test)] <= alpha under exchangeability!
    Lower Avg Set Size and higher Set Precision / Set F1 at guaranteed FNR <= alpha = strictly better!
    """
    P_cal = np.clip(np.asarray(P_cal, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    Y_cal = np.asarray(Y_cal, dtype=np.int64)
    P_test = np.clip(np.asarray(P_test, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    Y_test = np.asarray(Y_test, dtype=np.int64)

    cal_ne = Y_cal.sum(axis=1) > 0
    te_ne = Y_test.sum(axis=1) > 0
    Pc, Yc = P_cal[cal_ne], Y_cal[cal_ne]
    Pt, Yt = P_test[te_ne], Y_test[te_ne]
    n_cal = len(Yc)
    yc_sum = Yc.sum(axis=1).astype(np.float64)
    yt_sum = Yt.sum(axis=1).astype(np.float64)
    L_dim = Y_test.shape[1]

    # Exact grid of thresholds t = 1 - lambda from 1.0 down to 0.0 (equivalent to lambda from 0 to 1)
    # Include all exact unique positive scores on calibration set + fine uniform grid for exact infimum
    pos_scores = np.unique(Pc[Yc == 1])
    grid_t = np.unique(np.concatenate([np.linspace(0.0, 1.0, 501), pos_scores]))
    # Sort descending so lambda = 1 - t increases monotonically and FNR decreases monotonically!
    grid_t_desc = grid_t[::-1]

    out = {}
    for alpha in alphas:
        chosen_t = 0.0
        for t in grid_t_desc:
            C_c = (Pc >= t)
            tp_c = np.sum(C_c & (Yc == 1), axis=1).astype(np.float64)
            fnr_sum = float(np.sum(1.0 - tp_c / yc_sum))
            if (fnr_sum + 1.0) / (n_cal + 1.0) <= alpha:
                chosen_t = float(t)
                break

        C_te = (Pt >= chosen_t)
        tp_t = np.sum(C_te & (Yt == 1), axis=1).astype(np.float64)
        c_sz = np.sum(C_te, axis=1).astype(np.float64)
        emp_fnr = float(np.mean(1.0 - tp_t / yt_sum))
        emp_recall = 1.0 - emp_fnr
        avg_size = float(np.mean(c_sz))
        norm_size = avg_size / float(L_dim)
        # Example-wise precision & F1 of the CRC tag set
        prec = float(np.mean(np.where(c_sz > 0, tp_t / np.maximum(c_sz, 1.0), 0.0)))
        ex_f1 = float(np.mean(2.0 * tp_t / np.maximum(c_sz + yt_sum, 1.0)))
        key = f"fnr_{int(round(alpha * 100)):02d}"
        out[key] = {
            "threshold": chosen_t,
            "empirical_fnr": emp_fnr,
            "empirical_recall": emp_recall,
            "avg_set_size": avg_size,
            "norm_set_size": norm_size,
            "set_precision": prec,
            "set_example_f1": ex_f1,
        }
    return out

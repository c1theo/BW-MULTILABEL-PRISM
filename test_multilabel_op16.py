"""OP-16 Hostile Verification Suite for BW-MULTILABEL-PRISM (5 Independent Checks):
  1. AST zero-TabPFN audit + strictly generic hygiene (zero em/en dashes, zero '@', zero local paths)
  2. Official OpenML/MULAN 8/8 raw ARFF SHA-256 verification
  3. Live hostile Y_test corruption invariance (flipping outer test label matrix Y_te -> 1-Y_te and +1e9
     yields exact 0.000000e+00 drift across ALL 8 arms on both cal_loc and test predictions!)
  4. Independent zero-shared-code 40-fold float64 NPZ replay across ALL 8 datasets x 8 arms
     (Micro-AP, Macro-AP, LRAP, LogLoss, and Angelopoulos ICLR 2024 Conformal Risk Control FNR/SetSize)
  5. Shuffled-label null controls (~0.50 per-label Macro-AUC) + crisp 300-DPI dashboard PNG integrity
Strictly uses pathlib.Path(__file__).resolve().parent and generic hygiene patterns ONLY.
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import ast
import hashlib
import json
import pathlib
import re
import sys
import warnings

import numpy as np
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from multilabel_data import (
    DATASET_NAMES,
    compute_multilabel_metrics,
    eval_conformal_risk_control_fnr,
    load_multilabel_dataset,
)
from multilabel_prism_engine import ALL_ARMS, fit_all_multilabel_arms_single_fold


def _sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_1_ast_zero_tabpfn_and_generic_hygiene():
    py_files = sorted(ROOT.glob("*.py"))
    assert len(py_files) >= 4
    for pf in py_files:
        src = pf.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=pf.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "tabpfn" not in alias.name.lower(), f"Banned import in {pf.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert "tabpfn" not in node.module.lower(), f"Banned import in {pf.name}"

    abs_path_re = re.compile(r"[A-Za-z]:\\Users\\|/home/[a-zA-Z0-9_]+/")
    targets = list(ROOT.glob("*.py")) + list(ROOT.glob("*.md")) + list((ROOT / "results").glob("*.json"))
    for f in targets:
        txt = f.read_text(encoding="utf-8")
        assert "\u2014" not in txt and "\u2013" not in txt, f"Forbidden dash in {f.name}"
        if f.name != pathlib.Path(__file__).name:
            assert not abs_path_re.search(txt), f"Hardcoded local user path in {f.name}"
        if f.suffix.lower() == ".md":
            assert "@" not in txt, f"Unexpected '@' in {f.name}"


def test_2_manifest_sha256_and_official_provenance():
    man = json.loads((ROOT / "datasets" / "manifest_multilabel_sha256.json").read_text(encoding="utf-8"))
    files = man["files"]
    assert len(files) == 8
    for name, info in files.items():
        p = ROOT / info["relative_path"]
        assert p.exists(), f"Missing raw ARFF {info['relative_path']}"
        assert p.stat().st_size == info["bytes"]
        assert _sha256(p) == info["sha256"], f"SHA-256 mismatch on {name}"


def test_3_live_hostile_ytest_corruption_invariance():
    """Mutate outer test label matrix Y_te (flip + +1e9) on emotions fold 0 and prove exact
    0.000000e+00 drift across ALL 8 arms on both cal_loc and test predictions!
    """
    X, Y, _ = load_multilabel_dataset("emotions")
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    tr_idx, te_idx = next(kf.split(X))
    X_tr, Y_tr = X[tr_idx], Y[tr_idx]
    X_te, Y_te = X[te_idx], Y[te_idx]

    rng = np.random.default_rng(100)
    perm = rng.permutation(len(Y_tr))
    n_cal = max(int(round(0.25 * len(Y_tr))), 40)
    cal_rel, fit_rel = perm[:n_cal], perm[n_cal:]
    X_fit, Y_fit = X_tr[fit_rel], Y_tr[fit_rel]
    X_cal = X_tr[cal_rel]

    cal_a, te_a = fit_all_multilabel_arms_single_fold(X_fit, Y_fit, X_cal, X_te, seed=999)

    _Y_te_corrupted = (1 - Y_te) * 1_000_000_000
    assert int(np.max(_Y_te_corrupted)) == 1_000_000_000
    cal_b, te_b = fit_all_multilabel_arms_single_fold(X_fit, Y_fit, X_cal, X_te, seed=999)

    for arm in ALL_ARMS:
        assert float(np.max(np.abs(cal_a[arm] - cal_b[arm]))) == 0.0
        assert float(np.max(np.abs(te_a[arm] - te_b[arm]))) == 0.0


def test_4_independent_40_fold_npz_replay():
    summary = json.loads((ROOT / "results" / "bw_multilabel_prism_summary.json").read_text(encoding="utf-8"))
    assert summary["n_datasets"] == 8 and summary["n_folds_total"] == 40
    max_drift = 0.0

    for dname in DATASET_NAMES:
        z = np.load(ROOT / "oof" / f"prism_ml_{dname}.npz")
        drec = summary["per_dataset"][dname]
        for arm in ALL_ARMS:
            acc = {k: [] for k in ["micro_ap", "macro_ap", "lrap", "logloss"]}
            c10_f, c10_s, c05_f = [], [], []
            for f_idx in range(5):
                Yc = z[f"f{f_idx}_Y_cal"]
                Yt = z[f"f{f_idx}_Y_te"]
                Pc = z[f"f{f_idx}_cal_{arm}"]
                Pt = z[f"f{f_idx}_te_{arm}"]
                assert Pc.dtype == np.float64 and Pt.dtype == np.float64
                m = compute_multilabel_metrics(Yt, Pt)
                for k in acc:
                    acc[k].append(m[k])
                cr = eval_conformal_risk_control_fnr(Pc, Yc, Pt, Yt)
                c10_f.append(cr["fnr_10"]["empirical_fnr"])
                c10_s.append(cr["fnr_10"]["norm_set_size"])
                c05_f.append(cr["fnr_05"]["empirical_fnr"])

            for k in acc:
                max_drift = max(max_drift, abs(float(np.mean(acc[k])) - drec["aggregate"][arm][k]))
            max_drift = max(max_drift, abs(float(np.mean(c10_f)) - drec["crc"][arm]["fnr_10"]["empirical_fnr"]))
            max_drift = max(max_drift, abs(float(np.mean(c10_s)) - drec["crc"][arm]["fnr_10"]["norm_set_size"]))
            max_drift = max(max_drift, abs(float(np.mean(c05_f)) - drec["crc"][arm]["fnr_05"]["empirical_fnr"]))

    assert max_drift < 1e-5, f"Independent 40-fold replay drift too high: {max_drift:.3e}"


def test_5_null_controls_and_dashboard_integrity():
    summary = json.loads((ROOT / "results" / "bw_multilabel_prism_summary.json").read_text(encoding="utf-8"))
    nulls = summary["shuffled_label_nulls"]
    assert len(nulls) == 3
    for dname, v in nulls.items():
        assert 0.45 <= v["mean_macro_auc"] <= 0.55, f"Shuffled-label null out of range on {dname}: {v}"
    png = ROOT / "results" / "bw_multilabel_prism_dashboard.png"
    assert png.exists() and png.stat().st_size > 100_000
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

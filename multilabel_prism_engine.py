"""BW-MULTILABEL-PRISM Core Engine:
  - 4 Orthogonal Commercial-Safe Multi-Label Base Families (ZERO TabPFN v2.5, strictly inside fit_loc):
      1. BR_L2LogReg (Binary-Relevance L2 Logistic Regression)
      2. BR_LightGBM (Binary-Relevance LightGBM, strictly n_jobs=1, force_col_wise=True)
      3. MultiLabel_XGBoost (Single-Pass Joint Vector-Leaf Multi-Output Tree XGBoost, n_jobs=1)
      4. MultiTask_ResMLP (Joint PyTorch Multi-Task Residual MLP predicting all L labels simultaneously)
  - Classical Correlated Baseline + 2 Controlled Ablations:
      5. CC_LightGBM (Classifier Chains, Read et al. MLJ 2011, n_jobs=1, force_col_wise=True)
      6. Abl_EqualAvg_NoCorr (Uniform equal-weight average of 4 base families, zero correlation stacking)
      7. Abl_Independent_MetaStack (Per-label independent logit stacker, zero cross-label features)
  - Flagship Method (OP-22B):
      8. BW_MULTILABEL_PRISM: Two-Stage Inside-fit_loc Label-Correlation Meta-Stacking fusing ALL 4
         base-family self-logits + full (L-1) cross-label co-occurrence logits/probabilities with
         inner-CV regularized L2 meta-learners, keeping cal_loc (25%) 100% DISJOINT & EXCHANGEABLE
         for exact Angelopoulos et al. (ICLR 2024) Conformal Risk Control (FNR <= 0.10 / 0.05)!
Strictly uses pathlib.Path(__file__).resolve().parent and single-threaded OpenMP hygiene.
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import warnings
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
import xgboost as xgb
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from multilabel_data import FoldMultiLabelPreprocessor

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message="X does not have valid feature names")

BASE_FAMILIES = [
    "BR_L2LogReg",
    "BR_LightGBM",
    "MultiLabel_XGBoost",
    "MultiTask_ResMLP",
]

ALL_ARMS = BASE_FAMILIES + [
    "CC_LightGBM",
    "Abl_EqualAvg_NoCorr",
    "Abl_Independent_MetaStack",
    "BW_MULTILABEL_PRISM",
]


def _safe_logit(P: np.ndarray) -> np.ndarray:
    return logit(np.clip(np.asarray(P, dtype=np.float64), 1e-5, 1.0 - 1e-5))


class MultiTaskResMLP(nn.Module):
    def __init__(self, in_dim: int, n_labels: int, hidden: int = 192, dropout: float = 0.25):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout))
        self.block1 = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden)
        )
        self.block2 = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden)
        )
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, n_labels))

    def forward(self, x):
        h = self.in_proj(x)
        h = h + self.block1(h)
        h = h + self.block2(h)
        return self.head(h)


def _fit_predict_multitask_mlp(
    Xtr_s: np.ndarray, Ytr: np.ndarray, Xevals_s: List[np.ndarray], seed: int
) -> List[np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)

    n, d = Xtr_s.shape
    L = Ytr.shape[1]
    hidden = 128 if n <= 1200 else 192
    model = MultiTaskResMLP(d, L, hidden=hidden, dropout=0.35)
    # Initialize output bias to log-odds prevalence for fast multi-label convergence
    prev = np.clip(Ytr.mean(axis=0), 1e-3, 1.0 - 1e-3)
    with torch.no_grad():
        model.head[-1].bias.copy_(torch.from_numpy(np.log(prev / (1.0 - prev)).astype(np.float32)))

    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1.5e-2)
    epochs = 24 if n <= 2500 else 20
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    bs = 64 if n <= 1000 else 128

    tx = torch.from_numpy(Xtr_s.astype(np.float32))
    ty = torch.from_numpy(Ytr.astype(np.float32))

    swa = None
    swa_n = 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for st in range(0, n, bs):
            idx = perm[st : st + bs]
            if len(idx) < 4:
                continue
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(tx[idx]), ty[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        if ep >= epochs - 5:
            if swa is None:
                swa = {k: v.detach().clone().float() for k, v in model.state_dict().items()}
            else:
                for k, v in model.state_dict().items():
                    swa[k] += v.detach().float()
            swa_n += 1

    model.load_state_dict({k: (v / swa_n).to(model.state_dict()[k].dtype) for k, v in swa.items()})
    model.eval()
    outs = []
    with torch.no_grad():
        for Xe in Xevals_s:
            bx = torch.from_numpy(Xe.astype(np.float32))
            p = torch.sigmoid(model(bx)).numpy().astype(np.float64)
            outs.append(np.clip(p, 1e-7, 1.0 - 1e-7))
    return outs


def _fit_predict_4_base_families(
    X_tr_raw: np.ndarray,
    Y_tr: np.ndarray,
    X_evals_raw: List[np.ndarray],
    seed: int,
    lgb_trees: int = 160,
    xgb_trees: int = 160,
) -> Dict[str, List[np.ndarray]]:
    """Fit all 4 orthogonal base multi-label families strictly on (X_tr_raw, Y_tr)."""
    prep = FoldMultiLabelPreprocessor().fit(X_tr_raw)
    Xtr_t = prep.transform_tree(X_tr_raw)
    Xtr_s = prep.transform_std(X_tr_raw)
    ev_t = [prep.transform_tree(Xe) for Xe in X_evals_raw]
    ev_s = [prep.transform_std(Xe) for Xe in X_evals_raw]
    n_ev = len(X_evals_raw)
    L = Y_tr.shape[1]
    colsample = 0.30 if Xtr_t.shape[1] >= 500 else 0.70

    out: Dict[str, List[np.ndarray]] = {}

    # 1. BR_L2LogReg (Binary-Relevance L2 Logistic Regression)
    lr_preds = [np.zeros((len(Xe), L), dtype=np.float64) for Xe in X_evals_raw]
    C_lr = 0.2 if Xtr_s.shape[1] >= 200 else 0.5
    for l in range(L):
        yl = Y_tr[:, l]
        if int(np.sum(yl)) < 2 or int(np.sum(yl)) > len(yl) - 2:
            p0 = float(np.clip(np.mean(yl), 1e-5, 1.0 - 1e-5))
            for ei in range(n_ev):
                lr_preds[ei][:, l] = p0
            continue
        clf = LogisticRegression(C=C_lr, max_iter=300, solver="lbfgs", random_state=seed + l)
        clf.fit(Xtr_s, yl)
        for ei in range(n_ev):
            lr_preds[ei][:, l] = np.clip(clf.predict_proba(ev_s[ei])[:, 1], 1e-7, 1.0 - 1e-7)
    out["BR_L2LogReg"] = lr_preds

    # 2. BR_LightGBM (strictly n_jobs=1, force_col_wise=True -> ZERO Windows OpenMP spinlock!)
    lgb_preds = [np.zeros((len(Xe), L), dtype=np.float64) for Xe in X_evals_raw]
    for l in range(L):
        yl = Y_tr[:, l]
        if int(np.sum(yl)) < 3 or int(np.sum(yl)) > len(yl) - 3:
            p0 = float(np.clip(np.mean(yl), 1e-5, 1.0 - 1e-5))
            for ei in range(n_ev):
                lgb_preds[ei][:, l] = p0
            continue
        m = lgb.LGBMClassifier(
            n_estimators=lgb_trees,
            learning_rate=0.05,
            num_leaves=23,
            min_child_samples=15,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=colsample,
            reg_alpha=0.5,
            reg_lambda=2.0,
            force_col_wise=True,
            random_state=seed + 100 + l,
            n_jobs=1,
            verbose=-1,
        )
        m.fit(Xtr_t, yl)
        for ei in range(n_ev):
            lgb_preds[ei][:, l] = np.clip(m.predict_proba(ev_t[ei])[:, 1], 1e-7, 1.0 - 1e-7)
    out["BR_LightGBM"] = lgb_preds

    # 3. MultiLabel_XGBoost (Single-Pass Joint Vector-Leaf Multi-Output Tree XGBoost, n_jobs=1!)
    xgb_preds = [np.zeros((len(Xe), L), dtype=np.float64) for Xe in X_evals_raw]
    active_cols = [l for l in range(L) if 2 <= int(np.sum(Y_tr[:, l])) <= len(Y_tr) - 2]
    const_cols = [l for l in range(L) if l not in active_cols]
    for l in const_cols:
        p0 = float(np.clip(np.mean(Y_tr[:, l]), 1e-5, 1.0 - 1e-5))
        for ei in range(n_ev):
            xgb_preds[ei][:, l] = p0
    if len(active_cols) > 0:
        xm = xgb.XGBClassifier(
            n_estimators=xgb_trees,
            max_depth=4,
            learning_rate=0.06,
            subsample=0.8,
            colsample_bytree=colsample,
            reg_alpha=0.5,
            reg_lambda=3.0,
            tree_method="hist",
            multi_strategy="multi_output_tree",
            n_jobs=1,
            random_state=seed + 200,
            verbosity=0,
        )
        xm.fit(Xtr_t, Y_tr[:, active_cols])
        for ei in range(n_ev):
            pm = xm.predict_proba(ev_t[ei]).astype(np.float64)
            if pm.ndim == 1:
                pm = pm[:, None]
            elif pm.shape[1] == 2 and len(active_cols) == 1:
                pm = pm[:, 1:2]
            xgb_preds[ei][:, active_cols] = np.clip(pm, 1e-7, 1.0 - 1e-7)
    out["MultiLabel_XGBoost"] = xgb_preds

    # 4. MultiTask_ResMLP (Joint PyTorch Multi-Task Residual MLP)
    out["MultiTask_ResMLP"] = _fit_predict_multitask_mlp(Xtr_s, Y_tr, ev_s, seed=seed + 300)
    return out


def _fit_predict_cc_lightgbm(
    X_tr_raw: np.ndarray, Y_tr: np.ndarray, X_evals_raw: List[np.ndarray], seed: int, lgb_trees: int = 160
) -> List[np.ndarray]:
    """Classical Classifier Chains (Read et al., MLJ 2011) using LightGBM (n_jobs=1, force_col_wise=True)
    ordered from highest-prevalence to lowest-prevalence labels (strictly inside fit_loc!).
    """
    prep = FoldMultiLabelPreprocessor().fit(X_tr_raw)
    Xtr = prep.transform_tree(X_tr_raw)
    evs = [prep.transform_tree(Xe) for Xe in X_evals_raw]
    L = Y_tr.shape[1]
    order = np.argsort(-Y_tr.mean(axis=0))

    preds = [np.zeros((len(Xe), L), dtype=np.float64) for Xe in X_evals_raw]
    tr_aug = Xtr
    ev_augs = [e.copy() for e in evs]

    colsample = 0.30 if Xtr.shape[1] >= 500 else 0.70
    for step, l in enumerate(order):
        yl = Y_tr[:, l]
        if int(np.sum(yl)) < 3 or int(np.sum(yl)) > len(yl) - 3:
            p0 = float(np.clip(np.mean(yl), 1e-5, 1.0 - 1e-5))
            for ei in range(len(evs)):
                preds[ei][:, l] = p0
                ev_augs[ei] = np.hstack([ev_augs[ei], np.full((len(evs[ei]), 1), p0, dtype=np.float32)])
            tr_aug = np.hstack([tr_aug, yl[:, None].astype(np.float32)])
            continue
        m = lgb.LGBMClassifier(
            n_estimators=lgb_trees, learning_rate=0.05, num_leaves=23, min_child_samples=15,
            subsample=0.8, subsample_freq=1, colsample_bytree=colsample, reg_alpha=0.5, reg_lambda=2.0,
            force_col_wise=True, random_state=seed + 500 + step, n_jobs=1, verbose=-1,
        )
        m.fit(tr_aug, yl)
        for ei in range(len(evs)):
            p = np.clip(m.predict_proba(ev_augs[ei])[:, 1], 1e-7, 1.0 - 1e-7)
            preds[ei][:, l] = p
            ev_augs[ei] = np.hstack([ev_augs[ei], p[:, None].astype(np.float32)])
        tr_aug = np.hstack([tr_aug, yl[:, None].astype(np.float32)])
    return preds


def _fit_predict_meta_stackers(
    oof_map: Dict[str, np.ndarray],
    Y_fit: np.ndarray,
    cal_map: Dict[str, np.ndarray],
    te_map: Dict[str, np.ndarray],
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit BOTH:
      - Abl_Independent_MetaStack: per-label L2 logit stacker over the 4 self-label base logits ONLY
      - BW_MULTILABEL_PRISM: 2-stage Label-Correlation Meta-Stacking combining the 4 self-label
        base logits + full (L-1) cross-label consensus logits & probabilities with inner-CV L2
        regularization strictly on fit_loc OOF!
    Returns (cal_indep, te_indep, cal_prism, te_prism).
    """
    n_fit, L = Y_fit.shape
    n_cal = len(cal_map[BASE_FAMILIES[0]])
    n_te = len(te_map[BASE_FAMILIES[0]])

    Z_oof = np.stack([_safe_logit(oof_map[m]) for m in BASE_FAMILIES], axis=2)  # (N_fit, L, 4)
    Z_cal = np.stack([_safe_logit(cal_map[m]) for m in BASE_FAMILIES], axis=2)
    Z_te = np.stack([_safe_logit(te_map[m]) for m in BASE_FAMILIES], axis=2)

    # First pass: independent per-label logit stacker (also produces sharp consensus features for Stage 2!)
    cal_indep = np.zeros((n_cal, L), dtype=np.float64)
    te_indep = np.zeros((n_te, L), dtype=np.float64)
    oof_indep = np.zeros((n_fit, L), dtype=np.float64)

    kf_m = KFold(n_splits=3, shuffle=True, random_state=seed + 19)
    m_splits = list(kf_m.split(Z_oof))

    for l in range(L):
        yl = Y_fit[:, l]
        if int(np.sum(yl)) < 3 or int(np.sum(yl)) > n_fit - 3:
            p0 = float(np.clip(np.mean(yl), 1e-5, 1.0 - 1e-5))
            oof_indep[:, l] = p0
            cal_indep[:, l] = p0
            te_indep[:, l] = p0
            continue
        X_s = Z_oof[:, l, :]
        # Inner OOF of independent stacker (prevents Stage 2 overfitting!)
        for tr_m, va_m in m_splits:
            if int(np.sum(yl[tr_m])) < 2 or int(np.sum(yl[tr_m])) > len(tr_m) - 2:
                oof_indep[va_m, l] = float(np.clip(np.mean(yl[tr_m]), 1e-5, 1.0 - 1e-5))
            else:
                clf_i = LogisticRegression(C=0.5, max_iter=300, random_state=seed + l)
                clf_i.fit(X_s[tr_m], yl[tr_m])
                oof_indep[va_m, l] = np.clip(clf_i.predict_proba(X_s[va_m])[:, 1], 1e-7, 1.0 - 1e-7)
        clf_f = LogisticRegression(C=0.5, max_iter=300, random_state=seed + l)
        clf_f.fit(X_s, yl)
        cal_indep[:, l] = np.clip(clf_f.predict_proba(Z_cal[:, l, :])[:, 1], 1e-7, 1.0 - 1e-7)
        te_indep[:, l] = np.clip(clf_f.predict_proba(Z_te[:, l, :])[:, 1], 1e-7, 1.0 - 1e-7)

    # Stage 2: Exact Convex Residual-Offset Cross-Label Correlation Meta-Stacking (BW_MULTILABEL_PRISM)
    # Fits logit P(Y_l=1|x) = z_self_l(x) + b_l + w_l^T phi_{-l}(x) via exact convex L2-penalized
    # BCE (L-BFGS-B), leaving Stage-1 self-logit z_self_l UNPENALIZED so weak-correlation labels
    # shrink smoothly to w_l -> 0 without distorting calibrated self-label log-odds!
    Zc_oof = _safe_logit(oof_indep)
    Zc_cal = _safe_logit(cal_indep)
    Zc_te = _safe_logit(te_indep)

    cal_prism = np.zeros((n_cal, L), dtype=np.float64)
    te_prism = np.zeros((n_te, L), dtype=np.float64)

    def _fit_offset_logistic(X_mat: np.ndarray, offset_z: np.ndarray, y: np.ndarray, l2_lam: float) -> Tuple[float, np.ndarray]:
        n_s, p_dim = X_mat.shape
        def _obj_grad(theta: np.ndarray):
            b = theta[0]
            w = theta[1:]
            z = offset_z + b + X_mat @ w
            p = expit(z)
            # Numerically stable BCE: log(1+exp(z)) - y*z
            loss = float(np.mean(np.logaddexp(0.0, z) - y * z)) + 0.5 * (l2_lam / n_s) * float(np.dot(w, w))
            diff = (p - y) / n_s
            gb = float(np.sum(diff))
            gw = X_mat.T @ diff + (l2_lam / n_s) * w
            return loss, np.concatenate([[gb], gw])

        res = minimize(
            _obj_grad,
            np.zeros(p_dim + 1, dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 120, "ftol": 1e-8},
        )
        return float(res.x[0]), res.x[1:]

    lam_grid = [5.0, 15.0, 45.0, 120.0, 350.0]
    for l in range(L):
        yl = Y_fit[:, l].astype(np.float64)
        if int(np.sum(yl)) < 4 or int(np.sum(yl)) > n_fit - 4:
            cal_prism[:, l] = cal_indep[:, l]
            te_prism[:, l] = te_indep[:, l]
            continue
        other = [j for j in range(L) if j != l]

        def _build_sib(Z_sib_mat: np.ndarray, P_sib_mat: np.ndarray) -> np.ndarray:
            sib_z = Z_sib_mat[:, other]
            sib_p = P_sib_mat[:, other]
            sib_sum = np.sum(sib_p, axis=1, keepdims=True)
            sib_max = np.max(sib_p, axis=1, keepdims=True)
            return np.hstack([sib_z, sib_sum, sib_max])

        Xm_oof = _build_sib(Zc_oof, oof_indep)
        Xm_cal = _build_sib(Zc_cal, cal_indep)
        Xm_te = _build_sib(Zc_te, te_indep)

        sc = StandardScaler().fit(Xm_oof)
        Xm_oof_s = sc.transform(Xm_oof)
        Xm_cal_s = sc.transform(Xm_cal)
        Xm_te_s = sc.transform(Xm_te)

        z0_oof = Zc_oof[:, l]
        z0_cal = Zc_cal[:, l]
        z0_te = Zc_te[:, l]

        best_ll = float(np.mean(np.logaddexp(0.0, z0_oof) - yl * z0_oof))
        best_lam = None
        for lam in lam_grid:
            p_cv = np.zeros(n_fit, dtype=np.float64)
            ok = True
            for tr_m, va_m in m_splits:
                if int(np.sum(yl[tr_m])) < 2 or int(np.sum(yl[tr_m])) > len(tr_m) - 2:
                    ok = False
                    break
                b_i, w_i = _fit_offset_logistic(Xm_oof_s[tr_m], z0_oof[tr_m], yl[tr_m], lam)
                p_cv[va_m] = np.clip(expit(z0_oof[va_m] + b_i + Xm_oof_s[va_m] @ w_i), 1e-7, 1.0 - 1e-7)
            if not ok:
                continue
            ll = float(np.mean(-(yl * np.log(p_cv) + (1.0 - yl) * np.log(1.0 - p_cv))))
            if ll < best_ll - 2e-4:
                best_ll = ll
                best_lam = lam

        if best_lam is None:
            cal_prism[:, l] = cal_indep[:, l]
            te_prism[:, l] = te_indep[:, l]
        else:
            b_f, w_f = _fit_offset_logistic(Xm_oof_s, z0_oof, yl, best_lam)
            cal_prism[:, l] = np.clip(expit(z0_cal + b_f + Xm_cal_s @ w_f), 1e-7, 1.0 - 1e-7)
            te_prism[:, l] = np.clip(expit(z0_te + b_f + Xm_te_s @ w_f), 1e-7, 1.0 - 1e-7)

    return cal_indep, te_indep, cal_prism, te_prism


def fit_all_multilabel_arms_single_fold(
    X_fit: np.ndarray,
    Y_fit: np.ndarray,
    X_cal: np.ndarray,
    X_te: np.ndarray,
    seed: int = 42,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Fit all 8 multi-label arms strictly on (X_fit, Y_fit) with ZERO access to Y_cal or Y_te!
    Returns (cal_preds_dict, test_preds_dict) so cal_loc stays 100% exchangeable for exact
    Angelopoulos et al. (ICLR 2024) Conformal Risk Control!
    """
    n_fit, L = Y_fit.shape
    in_lgb = 100 if L >= 18 else 140
    in_xgb = 90 if L >= 18 else 140
    full_lgb = 130 if L >= 18 else 180
    full_xgb = 120 if L >= 18 else 180

    # Inner 3-fold OOF strictly on fit_loc
    kf_in = KFold(n_splits=3, shuffle=True, random_state=seed + 5)
    oof_map = {m: np.zeros((n_fit, L), dtype=np.float64) for m in BASE_FAMILIES}
    for in_i, (itr, iva) in enumerate(kf_in.split(X_fit)):
        in_p = _fit_predict_4_base_families(
            X_fit[itr], Y_fit[itr], [X_fit[iva]], seed=seed + 100 + in_i, lgb_trees=in_lgb, xgb_trees=in_xgb
        )
        for m in BASE_FAMILIES:
            oof_map[m][iva] = in_p[m][0]

    # Full fit_loc -> predict disjoint cal_loc and outer test
    full_p = _fit_predict_4_base_families(
        X_fit, Y_fit, [X_cal, X_te], seed=seed + 400, lgb_trees=full_lgb, xgb_trees=full_xgb
    )
    cal_out: Dict[str, np.ndarray] = {m: full_p[m][0] for m in BASE_FAMILIES}
    te_out: Dict[str, np.ndarray] = {m: full_p[m][1] for m in BASE_FAMILIES}

    # 5. Classical Classifier Chains LightGBM
    cc_cal, cc_te = _fit_predict_cc_lightgbm(X_fit, Y_fit, [X_cal, X_te], seed=seed + 600, lgb_trees=full_lgb)
    cal_out["CC_LightGBM"] = cc_cal
    te_out["CC_LightGBM"] = cc_te

    # 6. Abl_EqualAvg_NoCorr
    cal_out["Abl_EqualAvg_NoCorr"] = np.clip(np.mean([cal_out[m] for m in BASE_FAMILIES], axis=0), 1e-7, 1.0 - 1e-7)
    te_out["Abl_EqualAvg_NoCorr"] = np.clip(np.mean([te_out[m] for m in BASE_FAMILIES], axis=0), 1e-7, 1.0 - 1e-7)

    # 7 & 8. Abl_Independent_MetaStack & Flagship BW_MULTILABEL_PRISM (Cross-Label Correlation Meta-Stacking!)
    cal_ind, te_ind, cal_pr, te_pr = _fit_predict_meta_stackers(oof_map, Y_fit, cal_out, te_out, seed=seed + 800)
    cal_out["Abl_Independent_MetaStack"] = cal_ind
    te_out["Abl_Independent_MetaStack"] = te_ind
    cal_out["BW_MULTILABEL_PRISM"] = cal_pr
    te_out["BW_MULTILABEL_PRISM"] = te_pr

    return cal_out, te_out

"""Metrics, DeLong test, corrected resampled t-test, calibration diagnostics, decision curves."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import (average_precision_score, brier_score_loss, cohen_kappa_score,
                             log_loss, matthews_corrcoef, roc_auc_score, roc_curve)

__all__ = [
    "expected_calibration_error", "classification_metrics", "bootstrap_metrics",
    "delong_ci", "delong_test", "corrected_ttest", "summarize_cv", "pairwise_vs_best",
    "hosmer_lemeshow", "calibration_slope_intercept", "threshold_table", "decision_curve",
    "gains_curve", "bootstrap_roc_band", "subgroup_performance",
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _strat_boot_idx(y, rng):
    """Stratified bootstrap indices (keeps class balance in every resample)."""
    y = np.asarray(y)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    return np.concatenate([rng.choice(pos, len(pos), replace=True),
                           rng.choice(neg, len(neg), replace=True)])


def _safe_auc(y, p):
    y = np.asarray(y)
    return roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan


def _safe_ap(y, p):
    y = np.asarray(y)
    return average_precision_score(y, p) if len(np.unique(y)) == 2 else np.nan


# ---------------------------------------------------------------------------
# core metrics
# ---------------------------------------------------------------------------
def expected_calibration_error(y, p, n_bins=10):
    """ECE = sum_b (n_b / n) * |mean(y_b) - mean(p_b)|  (equal-width bins)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def classification_metrics(y, p, thr=0.5):
    """Threshold-free + threshold-dependent metrics for a binary classifier."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, float)
    yh = (p >= thr).astype(int)

    tp = int(((yh == 1) & (y == 1)).sum())
    fp = int(((yh == 1) & (y == 0)).sum())
    fn = int(((yh == 0) & (y == 1)).sum())
    tn = int(((yh == 0) & (y == 0)).sum())

    sens = tp / (tp + fn) if (tp + fn) else np.nan
    spec = tn / (tn + fp) if (tn + fp) else np.nan
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * prec * sens / (prec + sens) if (prec + sens) and np.isfinite(sens) else 0.0

    prev = y.mean()
    brier = brier_score_loss(y, p)
    ref = prev * (1 - prev)
    both = len(np.unique(y)) == 2

    return {
        "ROC_AUC": _safe_auc(y, p),
        "PR_AUC": _safe_ap(y, p),
        "Brier": brier,
        "Brier_skill": 1 - brier / ref if ref > 0 else np.nan,
        "LogLoss": log_loss(y, np.clip(p, 1e-15, 1 - 1e-15), labels=[0, 1]),
        "ECE": expected_calibration_error(y, p),
        "KS": stats.ks_2samp(p[y == 1], p[y == 0]).statistic if both else np.nan,
        "Balanced_acc": (sens + spec) / 2,
        "Sensitivity": sens,
        "Specificity": spec,
        "Precision": prec,
        "F1": f1,
        "MCC": matthews_corrcoef(y, yh),
        "Cohen_kappa": cohen_kappa_score(y, yh),
    }


def bootstrap_metrics(y, p, thr, n_boot, seed):
    """Point estimate + stratified-bootstrap percentile 95% CI for every metric."""
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = _strat_boot_idx(y, rng)
        boots.append(classification_metrics(y[i], p[i], thr))
    B = pd.DataFrame(boots)
    point = pd.Series(classification_metrics(y, p, thr))
    return pd.DataFrame({"estimate": point,
                         "ci_low": B.quantile(0.025),
                         "ci_high": B.quantile(0.975)})


# ---------------------------------------------------------------------------
# DeLong test (Sun & Xu 2014 fast algorithm)
# ---------------------------------------------------------------------------
def _midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(N, dtype=float)
    out[J] = T
    return out


def _fast_delong(preds_sorted, m):
    """preds_sorted: (k, n_total) with the m positives first."""
    n = preds_sorted.shape[1] - m
    k = preds_sorted.shape[0]
    tx, ty, tz = np.empty((k, m)), np.empty((k, n)), np.empty((k, m + n))
    for r in range(k):
        tx[r] = _midrank(preds_sorted[r, :m])
        ty[r] = _midrank(preds_sorted[r, m:])
        tz[r] = _midrank(preds_sorted[r, :])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.atleast_2d(np.cov(v01)) / m + np.atleast_2d(np.cov(v10)) / n
    return aucs, cov


def _order(y):
    y = np.asarray(y).astype(int)
    return np.argsort(-y, kind="mergesort"), int(y.sum())


def delong_ci(y, p, alpha=0.05):
    """AUC with DeLong asymptotic (1 - alpha) confidence interval."""
    o, m = _order(y)
    aucs, cov = _fast_delong(np.asarray(p, float)[o][None, :], m)
    se = float(np.sqrt(max(cov[0, 0], 0.0)))
    zc = stats.norm.ppf(1 - alpha / 2)
    a = float(aucs[0])
    return a, float(max(0.0, a - zc * se)), float(min(1.0, a + zc * se))


def delong_test(y, p1, p2):
    """Paired DeLong test of H0: AUC1 = AUC2 (same subjects)."""
    o, m = _order(y)
    preds = np.vstack([np.asarray(p1, float), np.asarray(p2, float)])[:, o]
    aucs, cov = _fast_delong(preds, m)
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(var) if var > 0 else 0.0
    return aucs, float(z), float(2 * stats.norm.sf(abs(z)))


# ---------------------------------------------------------------------------
# Nadeau–Bengio corrected resampled t-test
# ---------------------------------------------------------------------------
def corrected_ttest(a, b, n_train, n_test):
    """t = mean(d) / sqrt((1/k + n_test/n_train) * var(d))."""
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[np.isfinite(d)]
    k = len(d)
    if k < 2:
        return float(np.mean(d)) if k else np.nan, np.nan, np.nan
    v = d.var(ddof=1)
    if v == 0:
        return float(d.mean()), np.nan, 1.0
    t = d.mean() / np.sqrt((1 / k + n_test / n_train) * v)
    return float(d.mean()), float(t), float(2 * stats.t.sf(abs(t), df=k - 1))


def summarize_cv(cv_df, metric):
    """Mean, SD and Nadeau–Bengio corrected 95% CI of a metric across outer folds."""
    rows = []
    for m, g in cv_df.groupby("model"):
        v = g.sort_values("fold")[metric].astype(float).values
        v = v[np.isfinite(v)]
        k = len(v)
        if k < 2:
            rows.append({"model": m, "mean": np.nan, "sd": np.nan,
                         "ci_low": np.nan, "ci_high": np.nan, "folds": k})
            continue
        se = np.sqrt((1 / k + g.n_test.mean() / g.n_train.mean()) * v.var(ddof=1))
        tq = stats.t.ppf(0.975, k - 1)
        rows.append({"model": m, "mean": v.mean(), "sd": v.std(ddof=1),
                     "ci_low": v.mean() - tq * se, "ci_high": v.mean() + tq * se, "folds": k})
    return pd.DataFrame(rows).set_index("model").sort_values("mean", ascending=False)


def pairwise_vs_best(cv_df, best, metric):
    piv = cv_df.pivot_table(index="fold", columns="model", values=metric, aggfunc="mean")
    ntr, nte = cv_df.n_train.mean(), cv_df.n_test.mean()
    rows = []
    for m in piv.columns:
        if m == best:
            continue
        diff, t, p = corrected_ttest(piv[best].values, piv[m].values, ntr, nte)
        rows.append({"comparison": f"{best} vs {m}", "mean_diff": diff, "t_corrected": t, "p": p})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# calibration
# ---------------------------------------------------------------------------
def hosmer_lemeshow(y, p, g=10):
    d = pd.DataFrame({"y": np.asarray(y, float), "p": np.asarray(p, float)})
    g = int(min(g, max(3, len(d) // 5)))
    d["bin"] = pd.qcut(d["p"].rank(method="first"), g, labels=False)
    grp = d.groupby("bin").agg(obs=("y", "sum"), exp=("p", "sum"), n=("y", "size"))
    denom = (grp.exp * (1 - grp.exp / grp.n)).clip(lower=1e-12)
    hl = float((((grp.obs - grp.exp) ** 2) / denom).sum())
    dof = g - 2
    return hl, int(dof), float(stats.chi2.sf(hl, dof))


def calibration_slope_intercept(y, p):
    """Cox (1958): slope from logit(y) ~ a + b*logit(p); CITL from offset-only model."""
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    lp = np.log(p / (1 - p))
    y = np.asarray(y, float)
    try:
        slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
        citl = sm.GLM(y, np.ones_like(lp), family=sm.families.Binomial(), offset=lp).fit().params[0]
        return float(slope), float(citl)
    except Exception:
        return np.nan, np.nan


# ---------------------------------------------------------------------------
# decision support
# ---------------------------------------------------------------------------
def threshold_table(y, p, grid=None):
    grid = np.round(np.arange(0.02, 0.981, 0.01), 2) if grid is None else np.asarray(grid)
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    rows = []
    for t in grid:
        yh = p >= t
        tp = int((yh & (y == 1)).sum()); fp = int((yh & (y == 0)).sum())
        fn = int((~yh & (y == 1)).sum()); tn = int((~yh & (y == 0)).sum())
        sens = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1); prec = tp / max(tp + fp, 1)
        f1 = 2 * prec * sens / (prec + sens) if (prec + sens) else 0.0
        f2 = 5 * prec * sens / (4 * prec + sens) if (4 * prec + sens) else 0.0
        rows.append({"threshold": float(t), "Sensitivity": sens, "Specificity": spec,
                     "Precision": prec, "F1": f1, "F2": f2, "Youden": sens + spec - 1,
                     "Flag_rate": float(yh.mean())})
    return pd.DataFrame(rows)


def decision_curve(y, probs, thresholds=None):
    """Net benefit (Vickers & Elkin 2006): NB(pt) = TP/n - FP/n * pt/(1-pt)."""
    t = np.linspace(0.01, 0.80, 80) if thresholds is None else np.asarray(thresholds)
    y = np.asarray(y).astype(int)
    n, prev = len(y), y.mean()
    out = {"threshold": t}
    for name, p in probs.items():
        p = np.asarray(p, float)
        out[name] = [((p >= s) & (y == 1)).sum() / n - ((p >= s) & (y == 0)).sum() / n * s / (1 - s)
                     for s in t]
    out["Treat all"] = prev - (1 - prev) * t / (1 - t)
    out["Treat none"] = np.zeros_like(t)
    return pd.DataFrame(out)


def gains_curve(y, p):
    y = np.asarray(y).astype(int)
    o = np.argsort(-np.asarray(p, float))
    return np.arange(1, len(y) + 1) / len(y), np.cumsum(y[o]) / max(y.sum(), 1)


def bootstrap_roc_band(y, p, n_boot, seed):
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    rng = np.random.default_rng(seed)
    grid = np.linspace(0, 1, 101)
    tprs = []
    for _ in range(n_boot):
        i = _strat_boot_idx(y, rng)
        fpr, tpr, _ = roc_curve(y[i], p[i])
        tprs.append(np.interp(grid, fpr, tpr))
    tprs = np.array(tprs)
    tprs[:, 0] = 0.0
    return grid, np.percentile(tprs, 2.5, axis=0), np.percentile(tprs, 97.5, axis=0)


def subgroup_performance(y, p, groups, thr, min_n=15):
    y, p, groups = np.asarray(y).astype(int), np.asarray(p, float), np.asarray(groups)
    rows = []
    for g in pd.unique(groups):
        m = groups == g
        yy, pp = y[m], p[m]
        yh = pp >= thr
        rows.append({
            "group": g, "n": int(m.sum()), "prevalence": float(yy.mean()),
            "ROC_AUC": roc_auc_score(yy, pp) if m.sum() >= min_n and len(np.unique(yy)) == 2 else np.nan,
            "Sensitivity": (yh & (yy == 1)).sum() / max((yy == 1).sum(), 1),
            "Flag_rate": float(yh.mean()),
            "Mean_predicted": float(pp.mean()),
            "Observed_rate": float(yy.mean()),
        })
    return pd.DataFrame(rows).sort_values("n", ascending=False).reset_index(drop=True)
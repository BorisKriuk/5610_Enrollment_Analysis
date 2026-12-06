"""Minimalist, publication-grade figures (PNG 300 dpi + vector PDF)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from . import config as C
from .evaluation import expected_calibration_error, gains_curve

INK, MUTED, LIGHT = "#1d2733", "#8a94a6", "#d9dde3"
PRIMARY, ACCENT, SECOND = "#1f4e79", "#c8553d", "#5b8e7d"
OTHERS = ["#7d8ca3", "#a3b1c6", "#5b8e7d", "#b39c82", "#9b8fb5", "#6c757d"]
DIV = LinearSegmentedColormap.from_list("div", [PRIMARY, "#f5f6f8", ACCENT])
SEQ = LinearSegmentedColormap.from_list("seq", ["#f5f6f8", PRIMARY])


def set_style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.facecolor": "white",
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.labelsize": 9, "axes.labelcolor": INK, "axes.edgecolor": "#4a5568", "axes.linewidth": 0.7,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": "#eceef1", "grid.linewidth": 0.6, "xtick.color": INK, "ytick.color": INK,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.frameon": False, "legend.fontsize": 7.5,
    })


def _save(fig, name):
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(C.FIG_DIR / f"{name}.{ext}")
    plt.close(fig)


def _title(ax, title, subtitle=None):
    ax.set_title(title, loc="left", pad=18 if subtitle else 8, color=INK)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=8, color=MUTED, ha="left", va="bottom")


def plot_missingness(miss):
    m = miss[miss > 0].sort_values()
    if m.empty:
        m = miss.sort_values().tail(10)
    fig, ax = plt.subplots(figsize=(6.5, 0.26 * len(m) + 1.3))
    ax.barh(range(len(m)), m.values, color=[ACCENT if v >= 50 else PRIMARY for v in m.values], height=0.6)
    for i, v in enumerate(m.values):
        ax.text(v + 1, i, f"{v:.1f}%", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(range(len(m))); ax.set_yticklabels(m.index, fontsize=7.5)
    ax.set_xlim(0, 112); ax.set_xlabel("Missing values (%)"); ax.grid(axis="y", visible=False)
    _title(ax, "Data completeness", "Columns ≥50% missing in red are removed")
    _save(fig, "fig01_missingness")


def plot_class_balance(y):
    c = y.value_counts().reindex([0, 1]).fillna(0)
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    ax.bar(["Retained (0)", "Dropout (1)"], c.values, color=[PRIMARY, ACCENT], width=0.55)
    for i, v in enumerate(c.values):
        ax.text(i, v, f"{int(v)}\n{v / c.sum():.1%}", ha="center", va="bottom", fontsize=8.5)
    ax.set_ylim(0, c.max() * 1.25); ax.set_ylabel("Respondents"); ax.grid(axis="x", visible=False)
    _title(ax, "Outcome distribution", f"n = {int(c.sum())}")
    _save(fig, "fig02_class_balance")


def plot_leakage_audit(audit):
    d = audit.dropna(subset=["cv_auc"]).sort_values("cv_auc")
    fig, ax = plt.subplots(figsize=(7, 0.25 * len(d) + 1.5))
    cols = [ACCENT if v >= C.LEAKAGE_AUC else ("#d4a373" if v >= 0.85 else MUTED) for v in d.cv_auc]
    ax.barh(range(len(d)), d.cv_auc - 0.5, left=0.5, color=cols, height=0.6)
    ax.axvline(C.LEAKAGE_AUC, ls="--", color=ACCENT, lw=0.8)
    ax.axvline(0.5, color=INK, lw=0.7)
    ax.set_yticks(range(len(d))); ax.set_yticklabels(d.column, fontsize=7.5)
    ax.set_xlim(0.4, 1.02); ax.set_xlabel("Univariate 5-fold CV ROC-AUC")
    ax.grid(axis="y", visible=False)
    _title(ax, "Target-leakage audit", f"Columns right of {C.LEAKAGE_AUC} almost determine the target on their own")
    _save(fig, "fig03_leakage_audit")


def plot_corr_heatmap(corr):
    n = corr.shape[0]
    mask = np.triu(np.ones((n, n), bool), k=1)
    fig, ax = plt.subplots(figsize=(0.42 * n + 2.2, 0.42 * n + 1.4))
    im = ax.imshow(np.ma.masked_array(corr.values, mask), cmap=DIV, vmin=-1, vmax=1)
    labels = [C.pretty(c) for c in corr.columns]
    ax.set_xticks(range(n)); ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(n)); ax.set_yticklabels(labels, fontsize=7)
    for i in range(n):
        for j in range(i):
            v = corr.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.5,
                        color="white" if abs(v) > 0.6 else INK)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.02); cb.outline.set_visible(False)
    cb.set_label("Spearman ρ", fontsize=8)
    _title(ax, "Spearman rank-correlation structure", "Lower triangle; includes binary target")
    _save(fig, "fig04_spearman_heatmap")


def plot_associations(grp):
    d = grp.dropna(subset=["rank_biserial"]).copy()
    d = d.loc[d.rank_biserial.abs().sort_values().index]
    y = np.arange(len(d)); sig = (d.q_fdr_bh < 0.05).values; v = d.rank_biserial.values
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.8, 0.28 * len(d) + 1.7), sharey=True,
                                 gridspec_kw={"width_ratios": [1.6, 1], "wspace": 0.08})
    a1.hlines(y, 0, v, color=LIGHT, lw=1.6)
    a1.scatter(v[~sig], y[~sig], s=26, facecolor="white", edgecolor=MUTED, zorder=3)
    a1.scatter(v[sig], y[sig], s=30, color=ACCENT, zorder=3)
    a1.axvline(0, color=INK, lw=0.8)
    for r in (-0.5, -0.3, 0.3, 0.5):
        a1.axvline(r, color=LIGHT, lw=0.7, ls=":")
    a1.set_yticks(y); a1.set_yticklabels([C.pretty(f) for f in d.feature])
    a1.set_xlabel("Rank-biserial r  (+ = higher among dropouts)")
    a1.legend(handles=[Line2D([], [], marker="o", ls="", color=ACCENT, label="BH-FDR q < 0.05"),
                       Line2D([], [], marker="o", ls="", mfc="white", mec=MUTED, label="n.s.")], loc="lower right")
    a2.barh(y, d.mutual_info_nats.fillna(0).values, color=PRIMARY, height=0.55)
    a2.set_xlabel("Mutual information (nats)")
    for a in (a1, a2):
        a.grid(axis="y", visible=False)
    _title(a1, "Bivariate association with dropout", "Mann–Whitney effect size and non-linear dependence")
    _save(fig, "fig05_associations")


def plot_forest(table, fit):
    d = table[table.term != "const"].sort_values("OR")
    y = np.arange(len(d)); sig = (d.p < 0.05).values
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(d) + 1.6))
    ax.hlines(y, d.CI_low, d.CI_high, color=np.where(sig, ACCENT, MUTED), lw=1.8)
    ax.scatter(d.OR, y, s=36, color=np.where(sig, ACCENT, MUTED), zorder=3, edgecolor="white")
    ax.axvline(1, color=INK, lw=0.8, ls="--")
    ax.set_xscale("log"); ax.set_yticks(y); ax.set_yticklabels([C.pretty(t) for t in d.term])
    ax.set_xlabel("Odds ratio per +1 SD (log scale, 95% Wald CI)")
    for yi, (_, r) in zip(y, d.iterrows()):
        ax.text(1.02, yi, f"{r.OR:.2f} [{r.CI_low:.2f}, {r.CI_high:.2f}]  p={r.p:.3g}",
                transform=ax.get_yaxis_transform(), va="center", fontsize=7.5, color=INK)
    ax.grid(axis="y", visible=False)
    _title(ax, "Multivariable logistic regression",
           f"{fit['method']} · McFadden R²={fit['McFadden_R2']:.3f} · LR χ²={fit['LR_chi2']:.1f}, p={fit['LR_p']:.2g}")
    _save(fig, "fig06_odds_ratio_forest")


def plot_cv_distribution(cv_df, summary, metric, best, name, higher_better=True):
    order = summary.sort_values("mean", ascending=higher_better).index.tolist()
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(6.6, 0.55 * len(order) + 1.3))
    for i, m in enumerate(order):
        vals = cv_df.loc[cv_df.model == m, metric].values
        col = ACCENT if m == best else PRIMARY
        ax.scatter(vals, i + rng.uniform(-0.13, 0.13, len(vals)), s=9, color=MUTED, alpha=0.55, lw=0)
        s = summary.loc[m]
        ax.hlines(i, s.ci_low, s.ci_high, color=col, lw=2.4)
        ax.scatter(s["mean"], i, s=50, color=col, zorder=3, edgecolor="white")
        ax.text(1.01, i, f"{s['mean']:.3f} [{s.ci_low:.3f}, {s.ci_high:.3f}]",
                transform=ax.get_yaxis_transform(), va="center", fontsize=7.5)
    ax.set_yticks(range(len(order))); ax.set_yticklabels(order)
    ax.set_xlabel(metric.replace("_", "-")); ax.grid(axis="y", visible=False)
    _title(ax, f"Nested cross-validation: {metric.replace('_', '-')}",
           "Dots = outer folds · bar = Nadeau–Bengio corrected 95% CI")
    _save(fig, name)


def plot_roc(y, probs, best, band=None):
    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    if band is not None:
        g, lo, hi = band
        ax.fill_between(g, lo, hi, color=ACCENT, alpha=0.13, lw=0, label="95% bootstrap band")
    i = 0
    for n, p in sorted(probs.items(), key=lambda kv: -roc_auc_score(y, kv[1])):
        fpr, tpr, _ = roc_curve(y, p); auc = roc_auc_score(y, p)
        if n == best:
            ax.plot(fpr, tpr, color=ACCENT, lw=2.2, label=f"{n}  {auc:.3f}", zorder=5)
        else:
            ax.plot(fpr, tpr, color=OTHERS[i % len(OTHERS)], lw=1.0, label=f"{n}  {auc:.3f}"); i += 1
    ax.plot([0, 1], [0, 1], ls=":", color=MUTED, lw=0.8)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.set_aspect("equal")
    ax.set_xlabel("False-positive rate (1 − specificity)"); ax.set_ylabel("True-positive rate (sensitivity)")
    ax.legend(loc="lower right", title="ROC-AUC (hold-out)", title_fontsize=7.5)
    _title(ax, "Discrimination: ROC curves", "Untouched hold-out test set")
    _save(fig, "fig09_roc_curves")


def plot_pr(y, probs, best):
    fig, ax = plt.subplots(figsize=(5.2, 5.0)); i = 0
    for n, p in sorted(probs.items(), key=lambda kv: -average_precision_score(y, kv[1])):
        pr, rc, _ = precision_recall_curve(y, p); ap = average_precision_score(y, p)
        if n == best:
            ax.step(rc, pr, where="post", color=ACCENT, lw=2.2, label=f"{n}  {ap:.3f}", zorder=5)
        else:
            ax.step(rc, pr, where="post", color=OTHERS[i % len(OTHERS)], lw=1.0, label=f"{n}  {ap:.3f}"); i += 1
    ax.axhline(np.mean(y), ls=":", color=MUTED, lw=0.8, label=f"Prevalence  {np.mean(y):.3f}")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.legend(loc="lower left", title="Average precision", title_fontsize=7.5)
    _title(ax, "Precision–recall trade-off", "More informative than ROC under class imbalance")
    _save(fig, "fig10_precision_recall")


def plot_calibration(y, probs, extra=""):
    fig = plt.figure(figsize=(5.4, 5.9))
    gs = fig.add_gridspec(2, 1, height_ratios=[3.2, 1], hspace=0.08)
    ax = fig.add_subplot(gs[0]); axh = fig.add_subplot(gs[1], sharex=ax)
    ax.plot([0, 1], [0, 1], ls="--", color=MUTED, lw=0.8, label="Perfect calibration")
    for (n, p), col in zip(probs.items(), [MUTED, ACCENT, PRIMARY]):
        fr, mp = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax.plot(mp, fr, marker="o", ms=4, lw=1.6, color=col,
                label=f"{n}  (ECE {expected_calibration_error(y, p):.3f})")
        axh.hist(p, bins=30, range=(0, 1), histtype="step", lw=1.2, color=col)
    ax.set_ylabel("Observed dropout rate"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend(loc="upper left"); plt.setp(ax.get_xticklabels(), visible=False)
    axh.set_xlabel("Predicted probability"); axh.set_ylabel("Count"); axh.grid(axis="x", visible=False)
    _title(ax, "Calibration: reliability diagram", extra or "Quantile bins (deciles)")
    _save(fig, "fig11_calibration")


def plot_decision_curve(dca, thr):
    fig, ax = plt.subplots(figsize=(6.2, 4.2)); t = dca.threshold
    ax.plot(t, dca["Treat all"], color=MUTED, lw=1, ls="--", label="Intervene with all")
    ax.axhline(0, color=INK, lw=0.8, label="Intervene with none")
    models = [c for c in dca.columns if c not in ("threshold", "Treat all", "Treat none")]
    for i, c in enumerate(models):
        ax.plot(t, dca[c], color=ACCENT if i == 0 else PRIMARY, lw=2 if i == 0 else 1.2, label=c)
    ymax = float(np.nanmax(dca[models].values))
    ax.set_ylim(-0.05 * max(ymax, 0.05), ymax * 1.15 + 1e-3)
    ax.axvline(thr, color=ACCENT, lw=0.7, ls=":")
    ax.set_xlabel("Threshold probability  pₜ"); ax.set_ylabel("Net benefit"); ax.legend()
    _title(ax, "Decision-curve analysis", "Net benefit = TP/n − FP/n · pₜ/(1−pₜ)")
    _save(fig, "fig12_decision_curve")


def plot_confusion(cm, thr):
    rown = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.3, 3.9))
    ax.imshow(rown, cmap=SEQ, vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n{rown[i, j]:.1%}", ha="center", va="center", fontsize=10,
                    color="white" if rown[i, j] > 0.55 else INK)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred. retained", "Pred. dropout"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Retained", "Dropout"]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    _title(ax, "Confusion matrix", f"Hold-out test · threshold = {thr:.2f}")
    _save(fig, "fig13_confusion_matrix")


def plot_threshold_curve(tab, thr, rule):
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    for c, col in zip(["Sensitivity", "Specificity", "Precision", rule], [ACCENT, PRIMARY, SECOND, INK]):
        ax.plot(tab.threshold, tab[c], color=col, lw=1.6 if c != rule else 2.2, label=c,
                ls="-" if c != rule else "--")
    ax.axvline(thr, color=MUTED, lw=0.8, ls=":")
    ax.text(thr, 1.02, f" t* = {thr:.2f}", fontsize=8, color=INK)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.05); ax.set_xlabel("Decision threshold"); ax.legend(loc="center right")
    _title(ax, "Threshold optimisation", f"Selected on out-of-fold training predictions (max {rule})")
    _save(fig, "fig14_threshold_selection")


def plot_risk_distribution(y, p, thr, ks):
    y = np.asarray(y); bins = np.linspace(0, 1, 31)
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for cls, col, lab in [(0, PRIMARY, "Retained"), (1, ACCENT, "Dropout")]:
        ax.hist(p[y == cls], bins, density=True, histtype="stepfilled", alpha=0.25, color=col)
        ax.hist(p[y == cls], bins, density=True, histtype="step", lw=1.4, color=col, label=lab)
    ax.axvline(thr, color=INK, lw=0.8, ls="--", label=f"Threshold {thr:.2f}")
    ax.set_xlabel("Predicted dropout probability"); ax.set_ylabel("Density"); ax.legend()
    _title(ax, "Risk-score separation", f"Kolmogorov–Smirnov D = {ks:.3f}")
    _save(fig, "fig15_risk_distribution")


def plot_gains(y, p):
    y = np.asarray(y); frac, cum = gains_curve(y, p); prev = y.mean()
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot(np.r_[0, frac], np.r_[0, cum], color=ACCENT, lw=2, label="Model")
    ax.plot([0, prev, 1], [0, 1, 1], color=MUTED, ls="--", lw=0.9, label="Perfect")
    ax.plot([0, 1], [0, 1], ls=":", color=MUTED, lw=0.9, label="Random")
    k = max(int(np.ceil(0.2 * len(y))), 1); cap = cum[k - 1]
    ax.scatter([0.2], [cap], color=ACCENT, zorder=4, s=25)
    ax.annotate(f"Top 20% flagged → {cap:.0%} of dropouts (lift {cap / 0.2:.1f}×)", xy=(0.2, cap),
                xytext=(0.3, max(cap - 0.22, 0.08)), fontsize=8,
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_xlabel("Share of students contacted (ranked by risk)"); ax.set_ylabel("Share of dropouts captured")
    ax.legend(loc="lower right")
    _title(ax, "Cumulative gains", "Operational value of risk ranking")
    _save(fig, "fig16_cumulative_gains")


def plot_permutation_test(score, null, p):
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    ax.hist(null, bins=25, color=LIGHT, edgecolor="white", label="Null (labels permuted)")
    ax.axvline(score, color=ACCENT, lw=2, label=f"Observed AUC = {score:.3f}")
    ax.axvline(0.5, color=MUTED, lw=0.8, ls=":")
    ax.set_xlabel("Cross-validated ROC-AUC"); ax.set_ylabel("Frequency"); ax.legend(loc="upper center")
    _title(ax, "Label-permutation significance test", f"Ojala & Garriga (2010) · p = {p:.4f}")
    _save(fig, "fig17_permutation_test")


def plot_learning_curve(sizes, tr, va):
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    for sc, col, lab in [(tr, PRIMARY, "Training"), (va, ACCENT, "Cross-validation")]:
        m, s = np.nanmean(sc, axis=1), np.nanstd(sc, axis=1)
        ax.plot(sizes, m, marker="o", ms=4, color=col, lw=1.8, label=lab)
        ax.fill_between(sizes, m - s, m + s, color=col, alpha=0.12, lw=0)
    ax.set_xlabel("Training-set size"); ax.set_ylabel("ROC-AUC"); ax.legend(loc="lower right")
    _title(ax, "Learning curve", "Bias–variance diagnosis (±1 SD across folds)")
    _save(fig, "fig18_learning_curve")


def plot_perm_importance(imp, top=15):
    d = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.6, 0.32 * len(d) + 1.4))
    ax.barh(range(len(d)), d["mean"], xerr=d["std"], color=PRIMARY, height=0.6,
            error_kw=dict(ecolor=MUTED, lw=0.8, capsize=2))
    ax.axvline(0, color=INK, lw=0.7)
    ax.set_yticks(range(len(d))); ax.set_yticklabels([C.pretty(f) for f in d.feature])
    ax.set_xlabel("Mean decrease in ROC-AUC when permuted"); ax.grid(axis="y", visible=False)
    _title(ax, "Permutation feature importance", "Model-agnostic · hold-out test set · ±1 SD")
    _save(fig, "fig19_permutation_importance")


def plot_coef_stability(coef, top=18):
    d = coef.head(top).iloc[::-1]; y = np.arange(len(d))
    stable = (d.sign_stability >= 0.9).values
    fig, ax = plt.subplots(figsize=(7.0, 0.32 * len(d) + 1.5))
    ax.hlines(y, d.ci_low, d.ci_high, color=np.where(stable, PRIMARY, MUTED), lw=1.8)
    ax.scatter(d["median"], y, color=np.where(stable, PRIMARY, MUTED), s=30, zorder=3, edgecolor="white")
    ax.axvline(0, color=INK, lw=0.8, ls="--")
    ax.set_yticks(y); ax.set_yticklabels([C.pretty(f) for f in d.feature])
    for yi, s in zip(y, d.sign_stability):
        ax.text(1.01, yi, f"{s:.0%}", transform=ax.get_yaxis_transform(), va="center", fontsize=7.5)
    ax.set_xlabel("Standardised log-odds coefficient (bootstrap median, 95% CI)"); ax.grid(axis="y", visible=False)
    _title(ax, "Coefficient stability (bootstrap)", "Right column = sign stability; dark = ≥90% consistent")
    _save(fig, "fig20_coefficient_stability")


def plot_shap(pipe, X, max_rows=300):
    try:
        import shap
    except ImportError:
        return False
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    prep, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    Xs = X.iloc[:max_rows]; Xt = prep.transform(Xs)
    names = [C.pretty(n) for n in prep.get_feature_names_out()]
    if isinstance(clf, (RandomForestClassifier, HistGradientBoostingClassifier)):
        sv = shap.TreeExplainer(clf).shap_values(Xt)
    elif isinstance(clf, LogisticRegression):
        sv = shap.LinearExplainer(clf, Xt).shap_values(Xt)
    else:
        Xt = Xt[:100]
        sv = shap.KernelExplainer(lambda a: clf.predict_proba(a)[:, 1], shap.sample(Xt, 40)).shap_values(Xt, nsamples=150)
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    plt.figure()
    shap.summary_plot(sv, Xt[:len(sv)], feature_names=names, show=False, max_display=15, plot_size=(7, 5))
    plt.gca().set_title("SHAP: local contributions to dropout risk", loc="left", fontweight="bold")
    _save(plt.gcf(), "fig21_shap_summary")
    return True
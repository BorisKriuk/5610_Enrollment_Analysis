"""Leak-proof pipelines, model zoo, nested cross-validation, bootstrap coefficient stability."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (GridSearchCV, ParameterGrid, RandomizedSearchCV,
                                     RepeatedStratifiedKFold, StratifiedKFold)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from . import config as C
from . import evaluation as E


def build_preprocessor(numeric, categorical, text=None):
    num = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                    ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
                    ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                             min_frequency=0.03, sparse_output=False))])
    transformers = [("num", num, list(numeric)), ("cat", cat, list(categorical))]
    if text:
        # TfidfVectorizer needs a 1-D input -> pass the column name as a plain string
        transformers.append(("txt", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=300,
                                                    sublinear_tf=True), text))
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.0)


def get_model_specs(fast=False):
    rs = C.RANDOM_STATE
    # No class re-weighting: keeps probabilities calibrated; imbalance handled via threshold choice.
    return {
        "Baseline (prior)": (DummyClassifier(strategy="prior"), {}),
        "Logistic (L2)": (LogisticRegression(max_iter=5000),
                          {"clf__C": np.logspace(-3, 2, 12)}),
        "Elastic-net logit": (LogisticRegression(penalty="elasticnet", solver="saga", max_iter=20000),
                              {"clf__C": np.logspace(-2.5, 1.5, 9),
                               "clf__l1_ratio": [0.15, 0.5, 0.85]}),
        "Random forest": (RandomForestClassifier(n_estimators=250 if fast else 500, n_jobs=1,
                                                 random_state=rs),
                          {"clf__max_depth": [None, 4, 8, 16],
                           "clf__min_samples_leaf": [1, 3, 5, 10],
                           "clf__max_features": ["sqrt", 0.3, 0.6]}),
        "Gradient boosting": (HistGradientBoostingClassifier(random_state=rs),
                              {"clf__learning_rate": [0.03, 0.06, 0.1],
                               "clf__max_depth": [2, 3, 5, None],
                               "clf__max_leaf_nodes": [7, 15, 31],
                               "clf__min_samples_leaf": [10, 20, 40],
                               "clf__l2_regularization": [0.0, 0.5, 2.0],
                               "clf__max_iter": [150, 300]}),
        "SVM (RBF)": (SVC(kernel="rbf", probability=True, random_state=rs),
                      {"clf__C": np.logspace(-1, 1.5, 6),
                       "clf__gamma": ["scale", 0.003, 0.01, 0.03, 0.1]}),
    }


def make_search(estimator, grid, features, n_inner, n_iter, seed, n_jobs=-1):
    numeric, categorical, text = features
    pipe = Pipeline([("prep", build_preprocessor(numeric, categorical, text)),
                     ("clf", clone(estimator))])
    if not grid:
        return pipe
    inner = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=seed)
    if len(ParameterGrid(grid)) <= n_iter:
        return GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner, n_jobs=n_jobs,
                            refit=True, error_score=np.nan)
    return RandomizedSearchCV(pipe, grid, n_iter=n_iter, scoring="roc_auc", cv=inner,
                              n_jobs=n_jobs, refit=True, random_state=seed, error_score=np.nan)


def best_estimator(search):
    return search.best_estimator_ if hasattr(search, "best_estimator_") else search


def nested_cv(specs, X, y, features, n_outer, n_repeats, n_inner, n_iter, seed, n_jobs, log=print):
    """Outer loop = unbiased generalisation estimate; inner loop = hyper-parameter tuning."""
    outer = RepeatedStratifiedKFold(n_splits=n_outer, n_repeats=n_repeats, random_state=seed)
    records = []
    for fold, (tr, te) in enumerate(outer.split(X, y)):
        for name, (est, grid) in specs.items():
            search = make_search(est, grid, features, n_inner, n_iter, seed + fold, n_jobs)
            search.fit(X.iloc[tr], y.iloc[tr])
            p = search.predict_proba(X.iloc[te])[:, 1]
            records.append({"model": name, "fold": fold, "repeat": fold // n_outer,
                            "n_train": len(tr), "n_test": len(te),
                            **E.classification_metrics(y.iloc[te].values, p, 0.5)})
        log(f"   outer fold {fold + 1}/{n_outer * n_repeats} done")
    return pd.DataFrame(records)


def bootstrap_coefficients(pipe, X, y, n_boot, seed):
    """Refit a fitted linear pipeline on bootstrap resamples -> coefficient CIs & sign stability."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        yb = y.iloc[idx]
        if yb.nunique() < 2:
            continue
        m = clone(pipe).fit(X.iloc[idx], yb)
        names = m.named_steps["prep"].get_feature_names_out()
        rows.append(pd.Series(m.named_steps["clf"].coef_[0], index=names))
    B = pd.DataFrame(rows)
    med = B.median()
    sign_stab = np.sign(B).eq(np.sign(med), axis="columns").sum() / B.notna().sum()
    return pd.DataFrame({
        "feature": B.columns,
        "median": med.values,
        "ci_low": B.quantile(0.025).values,
        "ci_high": B.quantile(0.975).values,
        "sign_stability": sign_stab.values,
        "presence_freq": B.notna().mean().values,
    }).sort_values("median", key=np.abs, ascending=False).reset_index(drop=True)
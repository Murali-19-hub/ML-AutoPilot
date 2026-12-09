"""Model registry, cross-validation training, hyperparameter tuning, and evaluation charts."""

import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn import metrics as M
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    cross_val_score,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, PolynomialFeatures
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from src.preprocessing import build_preprocessor, tidy_features

JOBS = 1 if os.environ.get("RENDER") else min(4, os.cpu_count() or 1)


def get_model_zoo(is_classification: bool) -> dict[str, tuple[object, dict]]:
    """Return available estimators and their hyperparameter search grids."""
    forest_grid = {
        "n_estimators": [100, 200],
        "max_depth": [None, 8, 12],
        "min_samples_leaf": [1, 3, 6],
    }
    gb_grid = {
        "n_estimators": [80, 150],
        "learning_rate": [0.05, 0.1],
        "max_depth": [3, 5],
    }
    tree_grid = {"max_depth": [None, 3, 5, 10], "min_samples_leaf": [1, 5]}
    svm_grid = {"C": [0.1, 1.0, 10.0]}
    knn_grid = {"n_neighbors": [3, 5, 9]}

    if is_classification:
        zoo = {
            "Random Forest Classifier": (RandomForestClassifier(n_estimators=100, random_state=42), forest_grid),
            "Gradient Boosting Classifier": (GradientBoostingClassifier(random_state=42), gb_grid),
            "Logistic Regression": (LogisticRegression(max_iter=2000), svm_grid),
            "Decision Tree Classifier": (DecisionTreeClassifier(random_state=42), tree_grid),
            "K-Nearest Neighbors": (KNeighborsClassifier(), knn_grid),
            "Naive Bayes": (GaussianNB(), {"var_smoothing": [1e-9, 1e-7]}),
            "Support Vector Machine": (SVC(probability=True, random_state=42), svm_grid),
        }
    else:
        zoo = {
            "Random Forest Regressor": (RandomForestRegressor(n_estimators=100, random_state=42), forest_grid),
            "Gradient Boosting Regressor": (GradientBoostingRegressor(random_state=42), gb_grid),
            "Linear Regression": (LinearRegression(), {}),
            "Ridge Regression": (Ridge(), {"alpha": [0.1, 1.0, 10.0]}),
            "Lasso Regression": (Lasso(max_iter=5000), {"alpha": [0.01, 0.1, 1.0]}),
            "Polynomial Regression": (
                Pipeline([("poly", PolynomialFeatures()), ("lin", Ridge())]),
                {"poly__degree": [2]},
            ),
            "Decision Tree Regressor": (DecisionTreeRegressor(random_state=42), tree_grid),
            "Support Vector Regressor": (SVR(), svm_grid),
        }

    for pkg, display, prefix in (("xgboost", "XGBoost", "XGB"), ("lightgbm", "LightGBM", "LGBM")):
        try:
            mod = __import__(pkg)
            cls_name = prefix + ("Classifier" if is_classification else "Regressor")
            extra = {"verbose": -1} if pkg == "lightgbm" else {}
            estimator = getattr(mod, cls_name)(random_state=42, n_jobs=1, **extra)
            zoo[display] = (estimator, {"n_estimators": [80, 160], "learning_rate": [0.03, 0.1, 0.25]})
        except Exception:
            pass

    return zoo


def score_model(pipe: Pipeline, X: pd.DataFrame, y: pd.Series, is_classification: bool) -> dict[str, float]:
    """Compute classification or regression evaluation metrics on a holdout split."""
    preds = pipe.predict(X)
    if is_classification:
        metrics = {
            "Accuracy": float(M.accuracy_score(y, preds)),
            "Precision": float(M.precision_score(y, preds, average="weighted", zero_division=0)),
            "Recall": float(M.recall_score(y, preds, average="weighted", zero_division=0)),
            "F1 Score": float(M.f1_score(y, preds, average="weighted", zero_division=0)),
        }
        if hasattr(pipe, "predict_proba") and len(pipe.classes_) == 2 and y.nunique() == 2:
            metrics["ROC AUC"] = float(M.roc_auc_score(y, pipe.predict_proba(X)[:, 1]))
        return metrics

    mse = float(M.mean_squared_error(y, preds))
    return {
        "R2": float(M.r2_score(y, preds)),
        "MAE": float(M.mean_absolute_error(y, preds)),
        "MSE": mse,
        "RMSE": float(mse ** 0.5),
    }


def format_metric(value: float, is_classification: bool) -> str:
    """Format a metric value as percentage (classification) or decimal (regression)."""
    return f"{value:.2%}" if is_classification else f"{value:,.3f}"


def train_models(
    df: pd.DataFrame,
    target: str,
    feats: list[str],
    num_impute: str,
    scale: bool,
    scaler_name: str,
    cat_impute: str,
    encoding: str,
    test_pct: int,
    seed: int,
    is_classification: bool,
    folds: int,
    selected_names: list[str],
    progress_cb=None,
) -> tuple[dict, dict, list[str]]:
    """Train one or more algorithms with cross-validation and return (runs, cfg, warnings)."""
    if not feats:
        raise ValueError("Select at least one feature before training.")

    data = df.dropna(subset=[target]).copy()
    X = tidy_features(data[feats])
    y = data[target]
    classes = None

    if is_classification:
        encoder = LabelEncoder()
        y = pd.Series(encoder.fit_transform(y.astype(str)), index=X.index)
        classes = list(encoder.classes_)
        if y.nunique() < 2:
            raise ValueError("Classification requires at least two distinct target classes.")
    elif not pd.api.types.is_numeric_dtype(y):
        raise ValueError("Regression requires a numeric target column.")

    stratify_y = y if is_classification and y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_pct / 100.0, random_state=seed, stratify=stratify_y
    )

    num_cols = [c for c in feats if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in feats if c not in num_cols]
    preprocessor = build_preprocessor(
        num_cols=num_cols,
        cat_cols=cat_cols,
        num_impute=num_impute,
        scale=scale,
        scaler_name=scaler_name,
        cat_impute=cat_impute,
        encoding=encoding,
    )

    zoo = get_model_zoo(is_classification)
    scoring = "accuracy" if is_classification else "r2"
    runs = {}
    warnings = []

    for idx, name in enumerate(selected_names):
        if name not in zoo:
            continue
        estimator = zoo[name][0]
        try:
            pipe = Pipeline([("prep", preprocessor), ("model", estimator)])
            cv_score = float(
                cross_val_score(
                    pipe, X_train, y_train, cv=folds, scoring=scoring, error_score="raise", n_jobs=JOBS
                ).mean()
            )
            pipe.fit(X_train, y_train)
            runs[name] = {
                "pipe": pipe,
                "base": name,
                "cv": cv_score,
                "test": score_model(pipe, X_test, y_test, is_classification),
            }
        except Exception as exc:
            warnings.append(f"{name}: {exc}")
        if progress_cb is not None:
            progress_cb((idx + 1) / max(1, len(selected_names)))

    if not runs:
        raise ValueError("No models succeeded. Check your feature selection or target column.")

    cfg = {
        "cls": is_classification,
        "target": target,
        "feats": feats,
        "split": (X_train, X_test, y_train, y_test),
        "folds": folds,
        "metric": scoring,
        "classes": classes,
    }
    return runs, cfg, warnings


def optimize_model(
    runs: dict,
    cfg: dict,
    model_name: str,
    technique: str,
) -> dict:
    """Run GridSearchCV or RandomizedSearchCV and keep tuned model only if it improves CV."""
    X_train, X_test, y_train, y_test = cfg["split"]
    is_cls = cfg["cls"]
    zoo = get_model_zoo(is_cls)
    raw_grid = zoo[model_name][1]
    param_grid = {f"model__{k}": v for k, v in raw_grid.items()}

    if not param_grid:
        raise ValueError(f"{model_name} has no tunable hyperparameters in the search space.")

    total_combos = int(np.prod([len(v) for v in param_grid.values()]))
    sample_X = X_train.sample(min(len(X_train), 5000), random_state=0)
    sample_y = y_train.loc[sample_X.index]

    cv_kwargs = dict(cv=cfg["folds"], scoring=cfg["metric"], n_jobs=JOBS)
    base_pipe = runs[model_name]["pipe"]

    if technique.startswith("Grid"):
        search = GridSearchCV(base_pipe, param_grid, **cv_kwargs)
    else:
        search = RandomizedSearchCV(
            base_pipe, param_grid, n_iter=min(6, total_combos), random_state=42, **cv_kwargs
        )

    search.fit(sample_X, sample_y)
    if len(sample_X) < len(X_train):
        search.best_estimator_.fit(X_train, y_train)

    baseline_folds = cross_val_score(base_pipe, sample_X, sample_y, **cv_kwargs)
    before_cv = float(baseline_folds.mean())
    std_err = float(baseline_folds.std() / np.sqrt(len(baseline_folds)))
    improved = float(search.best_score_) > before_cv + std_err

    final_pipe = search.best_estimator_ if improved else base_pipe
    tuned_name = f"{model_name} (Tuned)"
    runs[tuned_name] = {
        "pipe": final_pipe,
        "base": model_name,
        "cv": float(search.best_score_) if improved else runs[model_name]["cv"],
        "test": score_model(final_pipe, X_test, y_test, is_cls),
    }

    primary_key = "Accuracy" if is_cls else "R2"
    before_test = runs[model_name]["test"][primary_key]
    after_test = runs[tuned_name]["test"][primary_key]
    clean_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}

    return {
        "tuned_name": tuned_name,
        "improved": improved,
        "params": clean_params,
        "before_cv": before_cv,
        "best_cv": float(search.best_score_),
        "before_test": before_test,
        "after_test": after_test,
        "primary_key": primary_key,
    }


def build_confusion_or_scatter_fig(pipe: Pipeline, cfg: dict) -> go.Figure:
    """Build Confusion Matrix for classification or Actual vs Predicted for regression."""
    _, X_test, _, y_test = cfg["split"]
    preds = pipe.predict(X_test)
    if cfg["cls"]:
        cm = M.confusion_matrix(y_test, preds, labels=list(range(len(cfg["classes"]))))
        return px.imshow(
            cm,
            x=cfg["classes"],
            y=cfg["classes"],
            text_auto=True,
            color_continuous_scale=px.defaults.color_continuous_scale,
            labels=dict(x="Predicted Class", y="Actual Class"),
            title="Confusion Matrix",
        )
    fig = px.scatter(
        x=y_test,
        y=preds,
        opacity=0.72,
        labels=dict(x="Actual Value", y="Predicted Value"),
        title="Actual vs Predicted",
    )
    min_v = float(min(np.min(y_test), np.min(preds)))
    max_v = float(max(np.max(y_test), np.max(preds)))
    fig.add_trace(go.Scatter(x=[min_v, max_v], y=[min_v, max_v], mode="lines", name="Ideal", line=dict(dash="dash", color="#f97316")))
    return fig


def build_roc_fig(pipe: Pipeline, cfg: dict) -> go.Figure | None:
    """Build ROC Curve figure for binary classification models that expose probabilities."""
    if not cfg["cls"] or len(cfg["classes"]) != 2 or not hasattr(pipe, "predict_proba"):
        return None
    _, X_test, _, y_test = cfg["split"]
    probs = pipe.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = M.roc_curve(y_test, probs)
    auc = M.roc_auc_score(y_test, probs)
    fig = go.Figure()
    accent = px.defaults.color_discrete_sequence[0] if px.defaults.color_discrete_sequence else "#22d3ee"
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"ROC (AUC = {auc:.3f})", line=dict(width=3, color=accent)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(dash="dash", color="#94a3b8")))
    fig.update_layout(title="ROC Curve", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
    return fig


def build_feature_importance_fig(pipe: Pipeline, cfg: dict) -> go.Figure:
    """Compute permutation feature importance and return a horizontal bar chart."""
    _, X_test, _, y_test = cfg["split"]
    imp = permutation_importance(pipe, X_test, y_test, n_repeats=4, random_state=42, scoring=cfg["metric"])
    imp_df = pd.DataFrame({"Feature": cfg["feats"], "Importance": imp.importances_mean}).sort_values("Importance")
    return px.bar(
        imp_df,
        x="Importance",
        y="Feature",
        orientation="h",
        color="Importance",
        color_continuous_scale="Tealgrn",
        title="Permutation Feature Importance",
    ).update_layout(coloraxis_showscale=False)

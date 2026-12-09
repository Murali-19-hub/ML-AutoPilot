"""Data cleaning, feature tidying, preprocessing pipelines, and train-test split helpers."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)

SCALERS = {
    "StandardScaler": StandardScaler,
    "MinMaxScaler": MinMaxScaler,
    "RobustScaler": RobustScaler,
}


def tidy_features(X: pd.DataFrame) -> pd.DataFrame:
    """Normalize infinities and convert non-numeric/boolean columns cleanly for sklearn."""
    cleaned = X.replace([np.inf, -np.inf], np.nan).copy()
    for col in cleaned.columns:
        if not pd.api.types.is_numeric_dtype(cleaned[col]) or pd.api.types.is_bool_dtype(cleaned[col]):
            cleaned[col] = cleaned[col].astype(str).astype(object).where(cleaned[col].notna(), np.nan)
    return cleaned


def apply_cleaning(
    df: pd.DataFrame,
    missing_strategy: str = "Fill during training",
    drop_duplicates: bool = True,
    outlier_cols: list[str] | None = None,
    drop_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Apply user-selected cleaning operations to a copy of the dataset."""
    out = df.copy()
    if drop_cols:
        keep_cols = [c for c in out.columns if c not in drop_cols]
        if len(keep_cols) >= 2:
            out = out[keep_cols]
    if drop_duplicates:
        out = out.drop_duplicates()
    if missing_strategy == "Remove rows with missing values":
        out = out.dropna()
    if outlier_cols:
        for col in outlier_cols:
            if col in out.columns and pd.api.types.is_numeric_dtype(out[col]):
                q1, q3 = out[col].quantile([0.25, 0.75])
                iqr = q3 - q1
                out[col] = out[col].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)
    return out.reset_index(drop=True)


def infer_problem_type(target_series: pd.Series) -> str:
    """Return 'Classification' or 'Regression' based on target dtype and cardinality."""
    if not pd.api.types.is_numeric_dtype(target_series) or target_series.nunique(dropna=True) <= 10:
        return "Classification"
    return "Regression"


def split_feature_types(df: pd.DataFrame, features: list[str]) -> tuple[list[str], list[str], pd.DataFrame]:
    """Partition selected features into numerical and categorical lists."""
    typed = tidy_features(df[features])
    num_cols = [c for c in features if pd.api.types.is_numeric_dtype(typed[c])]
    cat_cols = [c for c in features if c not in num_cols]
    return num_cols, cat_cols, typed


def build_preprocessor(
    num_cols: list[str],
    cat_cols: list[str],
    num_impute: str,
    scale: bool,
    scaler_name: str,
    cat_impute: str,
    encoding: str,
) -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer with leak-free fit during CV/training."""
    transformers = []

    if num_cols:
        scaler = SCALERS[scaler_name]() if scale else "passthrough"
        num_pipe = Pipeline([("impute", SimpleImputer(strategy=num_impute)), ("scale", scaler)])
        transformers.append(("num", num_pipe, num_cols))

    if cat_cols:
        fill_val = "Missing" if cat_impute == "constant" else None
        encoder = (
            OneHotEncoder(handle_unknown="ignore", max_categories=30, sparse_output=False)
            if encoding == "One-Hot"
            else OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        )
        cat_pipe = Pipeline(
            [
                ("impute", SimpleImputer(strategy=cat_impute, fill_value=fill_val)),
                ("encode", encoder),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))

    return ColumnTransformer(transformers)


def preview_preprocessed(
    typed_df: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    num_impute: str,
    scale: bool,
    scaler_name: str,
    cat_impute: str,
    encoding: str,
) -> pd.DataFrame:
    """Generate a small preview DataFrame showing transformed columns."""
    parts = []
    if num_cols:
        filled = SimpleImputer(strategy=num_impute, keep_empty_features=True).fit_transform(typed_df[num_cols])
        if scale:
            filled = SCALERS[scaler_name]().fit_transform(filled)
        parts.append(pd.DataFrame(filled, columns=num_cols))

    if cat_cols:
        if cat_impute == "constant":
            words = typed_df[cat_cols].fillna("Missing")
        else:
            words = typed_df[cat_cols].copy()
            for c in cat_cols:
                mode_vals = words[c].dropna().mode()
                words[c] = words[c].fillna(mode_vals.iloc[0] if not mode_vals.empty else "Missing")
        enc = (
            OneHotEncoder(max_categories=30, sparse_output=False)
            if encoding == "One-Hot"
            else OrdinalEncoder()
        )
        encoded = enc.fit_transform(words)
        parts.append(pd.DataFrame(encoded, columns=enc.get_feature_names_out(cat_cols)))

    if not parts:
        raise ValueError("Select at least one feature to preprocess.")
    return pd.concat(parts, axis=1).head(5)

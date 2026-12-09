"""Automated tests for ML AutoPilot data, preprocessing, modeling, and reporting."""

import io
import os
import sys
import unittest

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import load_dataset_bytes, load_sample_dataset
from src.modeling import (
    build_confusion_or_scatter_fig,
    build_feature_importance_fig,
    build_roc_fig,
    optimize_model,
    train_models,
)
from src.preprocessing import apply_cleaning, infer_problem_type, preview_preprocessed, split_feature_types
from src.reporting import build_html_report


class TestMLAutoPilot(unittest.TestCase):
    def test_sample_datasets_and_csv_roundtrip(self):
        for kind in ("credit", "house", "churn"):
            df, name = load_sample_dataset(kind)
            self.assertGreaterEqual(len(df), 500)
            self.assertTrue(name.endswith(".csv"))

            csv_bytes = df.to_csv(index=False).encode("utf-8")
            loaded = load_dataset_bytes(name, csv_bytes)
            self.assertEqual(loaded.shape, df.shape)

    def test_cleaning_and_preprocessing(self):
        df, _ = load_sample_dataset("credit")
        cleaned = apply_cleaning(df, missing_strategy="Remove rows with missing values", drop_duplicates=True, outlier_cols=["income"])
        self.assertEqual(int(cleaned.isna().sum().sum()), 0)

        feats = [c for c in cleaned.columns if c != "default"]
        num_cols, cat_cols, typed = split_feature_types(cleaned, feats)
        self.assertIn("income", num_cols)
        self.assertIn("gender", cat_cols)

        prev = preview_preprocessed(typed, num_cols, cat_cols, "median", True, "StandardScaler", "most_frequent", "One-Hot")
        self.assertEqual(len(prev), 5)

    def test_classification_train_optimize_and_report(self):
        df, name = load_sample_dataset("credit")
        self.assertEqual(infer_problem_type(df["default"]), "Classification")
        feats = [c for c in df.columns if c != "default"]

        runs, cfg, warns = train_models(
            df=df,
            target="default",
            feats=feats,
            num_impute="median",
            scale=True,
            scaler_name="StandardScaler",
            cat_impute="most_frequent",
            encoding="One-Hot",
            test_pct=20,
            seed=42,
            is_classification=True,
            folds=3,
            selected_names=["Random Forest Classifier", "Logistic Regression"],
        )
        self.assertEqual(warns, [])
        self.assertIn("Random Forest Classifier", runs)
        self.assertGreater(runs["Random Forest Classifier"]["test"]["Accuracy"], 0.70)

        opt = optimize_model(runs, cfg, "Logistic Regression", "Grid Search CV")
        self.assertIn(opt["tuned_name"], runs)

        pipe = runs[opt["tuned_name"]]["pipe"]
        self.assertIsNotNone(build_confusion_or_scatter_fig(pipe, cfg))
        self.assertIsNotNone(build_roc_fig(pipe, cfg))
        self.assertIsNotNone(build_feature_importance_fig(pipe, cfg))

        board = pd.DataFrame([{"Model": k, "CV Score": r["cv"], **r["test"]} for k, r in runs.items()])
        html = build_html_report(name, "default", "Classification", opt["tuned_name"], {"Accuracy": "85.00%"}, board, opt["params"])
        self.assertIn(b"ML AutoPilot", html)

    def test_regression_train_and_optimize(self):
        df, _ = load_sample_dataset("house")
        self.assertEqual(infer_problem_type(df["price"]), "Regression")
        feats = [c for c in df.columns if c != "price"]

        runs, cfg, warns = train_models(
            df=df,
            target="price",
            feats=feats,
            num_impute="median",
            scale=True,
            scaler_name="RobustScaler",
            cat_impute="most_frequent",
            encoding="One-Hot",
            test_pct=20,
            seed=42,
            is_classification=False,
            folds=3,
            selected_names=["Ridge Regression", "Random Forest Regressor"],
        )
        self.assertEqual(warns, [])
        self.assertGreater(runs["Ridge Regression"]["test"]["R2"], 0.85)

        opt = optimize_model(runs, cfg, "Ridge Regression", "Random Search CV")
        self.assertIn(opt["tuned_name"], runs)
        self.assertIsNotNone(build_confusion_or_scatter_fig(runs[opt["tuned_name"]]["pipe"], cfg))
        self.assertIsNone(build_roc_fig(runs[opt["tuned_name"]]["pipe"], cfg))


if __name__ == "__main__":
    unittest.main()

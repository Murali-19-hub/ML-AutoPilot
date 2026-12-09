"""ML AutoPilot — Machine Learning Automation Dashboard built with Streamlit."""

from html import escape
import io
import os
import subprocess
import sys
import time

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit.runtime import exists

if __name__ == "__main__" and not exists():
    here = os.path.dirname(os.path.abspath(__file__))
    sys.exit(
        subprocess.call(
            [sys.executable, "-m", "streamlit", "run", "app.py", "--theme.base=light"],
            cwd=here,
        )
    )

from src.data_loader import SUPPORTED_TYPES, load_dataset_bytes, load_sample_dataset
from src.eda import render_data_overview, render_eda_panel, summarize_dataframe
from src.modeling import (
    build_confusion_or_scatter_fig,
    build_feature_importance_fig,
    build_roc_fig,
    format_metric,
    get_model_zoo,
    optimize_model,
    train_models,
)
from src.preprocessing import (
    apply_cleaning,
    infer_problem_type,
    preview_preprocessed,
    split_feature_types,
    tidy_features,
)
from src.reporting import build_html_report, build_pdf_report, has_reportlab
from src.styles import (
    AURORA_THEME,
    PALETTE,
    configure_plotly,
    inject_css,
    render_card_header,
    render_chart,
    render_hero_banner,
    render_sidebar_stepper,
    render_status_box,
    render_telemetry_strip,
    render_top_header,
)

st.set_page_config(
    page_title="ML AutoPilot — Machine Learning Automation",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

S = st.session_state


def reset_training_state() -> None:
    """Clear downstream model training and optimization artifacts."""
    for key in ("runs", "cfg", "sig", "opt_result"):
        S.pop(key, None)


def set_active_dataset(df: pd.DataFrame, name: str, is_original: bool = True) -> None:
    """Validate and store an active dataset in session state."""
    clean_df = df.copy()
    clean_df.columns = pd.io.common.dedup_names([str(c) for c in clean_df.columns], False)
    for col in clean_df.columns:
        if clean_df[col].map(lambda val: isinstance(val, (list, dict))).any():
            clean_df[col] = clean_df[col].astype(str)

    if clean_df.empty or clean_df.shape[1] < 2:
        st.error("Dataset must contain at least 1 row and 2 columns.")
        return

    reset_training_state()
    if is_original:
        S.raw_df = clean_df.copy()
        S.pop("cleaned_info", None)
        S.pop("prepped", None)
        S.pop("splitted", None)
    S.df = clean_df
    S.name = name


def update_sidebar(test_pct: int = 20) -> None:
    """Render the live 8-step sidebar workflow tracker."""
    has_df = "df" in S
    has_clean = "cleaned_info" in S or "runs" in S
    has_prep = "prepped" in S or "runs" in S
    has_split = "splitted" in S or "runs" in S
    has_runs = "runs" in S
    has_opt = "opt_result" in S

    steps = [
        ("Upload Dataset", S.get("name", "Choose a CSV or dataset"), has_df),
        ("EDA", "View visual insights" if has_df else "Waiting for dataset", has_df),
        ("Data Cleaning", S.get("cleaned_info", "Handle missing values"), has_clean),
        ("Preprocessing", "Encode & scale features", has_prep),
        ("Train-Test Split", f"{100 - test_pct}% Train / {test_pct}% Test", has_split),
        ("Model Selection", "Choose or compare models", has_runs),
        ("Model Optimization", "Tune hyperparameters", has_opt),
        ("Results & Download", "Export report & model", has_runs),
    ]

    render_sidebar_stepper(steps)


def refresh_top_telemetry(active_df: pd.DataFrame) -> None:
    """Populate the hero status chips and 4-card telemetry KPI strip."""
    info = summarize_dataframe(active_df)
    best_chip = None
    best_val = "Pending"
    best_note = "Run AutoPilot or train a model"

    if "runs" in S and "cfg" in S:
        top_name = max(S.runs, key=lambda k: S.runs[k]["cv"])
        cls_flag = S.cfg["cls"]
        p_key = "Accuracy" if cls_flag else "R2"
        p_val = format_metric(S.runs[top_name]["test"][p_key], cls_flag)
        best_chip = f"{p_val} {p_key}"
        best_val = p_val
        best_note = f"{top_name} ({p_key})"

    with hero_slot.container():
        render_hero_banner(
            dataset_name=S.get("name"),
            row_count=info["rows"],
            best_score_label=best_chip,
        )

    health_pct = round(100.0 - float(info["missing_pct"]), 1)
    with telemetry_slot.container():
        render_telemetry_strip(
            [
                ("🔢", "Dataset Rows", f"{info['rows']:,}", f"{info['cols']} total columns"),
                ("🧩", "Feature Mix", f"{info['num_cols']}N / {info['cat_cols']}C", f"{info['memory_kb']} KB in memory"),
                ("💚", "Data Health", f"{health_pct}%", f"{info['missing']:,} missing · {info['duplicates']} dupes"),
                ("🏆", "Top Model Score", best_val, best_note),
            ]
        )


# ---------- Top Header & Theme Setup ----------
inject_css()
configure_plotly()
render_top_header()

hero_slot = st.empty()
telemetry_slot = st.empty()

with hero_slot.container():
    render_hero_banner(
        dataset_name=S.get("name"),
        row_count=len(S.df) if "df" in S else None,
    )

auto_slot = st.container(key="auto")
tab_discover, tab_prepare, tab_model, tab_results = st.container(key="phases").tabs(
    [
        "📂 1–2 · Upload & Explore",
        "🧪 3–5 · Clean, Preprocess & Split",
        "🤖 6–7 · Model & Optimize",
        "🏆 8 · Results & Predict",
    ]
)

# ---------- Step 1: Upload Dataset ----------
with tab_discover.container(key="card_upload"):
    render_card_header(1, "Upload Your Dataset", "Drag & drop CSV, Excel, JSON, Parquet, SQLite, or load a built-in sample")
    up_left, up_right = st.columns([1.15, 1], gap="large")

    S.upload_key_prefix = "up_"
    uploaded = up_left.file_uploader(
        "Drag and drop a dataset file here",
        type=SUPPORTED_TYPES,
        label_visibility="collapsed",
    )
    if uploaded is not None:
        try:
            parsed = load_dataset_bytes(uploaded.name, uploaded.getvalue())
            marker = (uploaded.file_id, parsed.shape, tuple(map(str, parsed.columns)))
            if S.get("upload_marker") != marker:
                S.upload_marker = marker
                set_active_dataset(parsed, uploaded.name, is_original=True)
        except Exception as exc:
            up_left.error(f"Could not read file: {exc}")

    up_left.caption("Or jump straight in with a ready-made dataset:")
    s1, s2, s3 = up_left.columns(3)
    if s1.button("💳 Credit Sample", width="stretch"):
        df_s, name_s = load_sample_dataset("credit")
        S.upload_marker = None
        set_active_dataset(df_s, name_s, is_original=True)
    if s2.button("🏠 House Prices", width="stretch"):
        df_s, name_s = load_sample_dataset("house")
        S.upload_marker = None
        set_active_dataset(df_s, name_s, is_original=True)
    if s3.button("📉 Customer Churn", width="stretch"):
        df_s, name_s = load_sample_dataset("churn")
        S.upload_marker = None
        set_active_dataset(df_s, name_s, is_original=True)

    with up_right:
        if "df" in S:
            info = summarize_dataframe(S.df)
            render_status_box(
                "Dataset Loaded Successfully!",
                (
                    f"<b>File:</b> {escape(S.name)}<br>"
                    f"<b>Rows:</b> {info['rows']:,} &nbsp;|&nbsp; <b>Columns:</b> {info['cols']}<br>"
                    f"<b>Features:</b> {info['num_cols']} numeric, {info['cat_cols']} categorical<br>"
                    f"<b>Missing Cells:</b> {info['missing']:,} ({info['missing_pct']}%) &nbsp;|&nbsp; "
                    f"<b>Memory:</b> {info['memory_kb']} KB"
                ),
                ready=True,
            )
        else:
            render_status_box(
                "Waiting for a Dataset",
                "Upload a file on the left or click one of the 3 sample datasets to unlock the ML pipeline.",
                ready=False,
            )

if "df" not in S:
    for tab in (tab_prepare, tab_model, tab_results):
        tab.info("Load a dataset in the **Upload & Explore** tab first to unlock this stage.")
    update_sidebar()
    st.stop()

run_autopilot = auto_slot.button(
    "⚡ RUN AUTOPILOT — Compare top models & tune the winner in one click",
    type="primary",
    width="stretch",
)
autopilot_start = time.time()
df = S.df
all_nums = df.select_dtypes("number").columns.tolist()

# ---------- Step 2: Data Overview & EDA (Side-by-Side like Mockup) ----------
ov_col, eda_col = tab_discover.columns([1, 1.35], gap="medium")

with ov_col.container(key="card_overview"):
    render_card_header(2, "Data Overview", "Inspect sample rows, summary statistics, and missingness")
    target = render_data_overview(df)

with eda_col.container(key="card_eda"):
    render_card_header("2b", "Exploratory Data Analysis", "Interactive target distribution, histograms, and feature relationships")
    render_eda_panel(df, target)

# ---------- Steps 3–5: Clean, Preprocess & Split ----------
c3, c4, c5 = tab_prepare.columns(3, gap="medium")

with c3.container(key="card_clean"):
    render_card_header(3, "Data Cleaning", "Handle missing values, duplicates, and extreme outliers")
    missing_mode = st.selectbox(
        "Missing values strategy",
        ["Fill during training", "Remove rows with missing values"],
    )
    drop_dups = st.checkbox("Remove duplicate rows", value=True)
    clip_cols = st.multiselect("Clip outliers (1.5× IQR)", [c for c in all_nums if c != target])
    drop_cols = st.multiselect("Drop unwanted / ID columns", [c for c in df.columns if c != target])

    btn_clean, btn_reset = st.columns(2)
    if btn_clean.button("Apply Cleaning", type="primary", width="stretch"):
        cleaned = apply_cleaning(
            df,
            missing_strategy=missing_mode,
            drop_duplicates=drop_dups,
            outlier_cols=clip_cols,
            drop_cols=drop_cols,
        )
        S.cleaned_info = f"{len(df):,} → {len(cleaned):,} rows"
        set_active_dataset(cleaned, S.name, is_original=False)
        st.rerun()
    if btn_reset.button("Reset Raw", width="stretch") and "raw_df" in S:
        set_active_dataset(S.raw_df, S.name, is_original=True)
        st.rerun()

    if "cleaned_info" in S:
        st.success(f"Cleaned: {S.cleaned_info}")
    else:
        st.caption("Tip: Missing values can also be safely imputed inside the training pipeline.")

with c4.container(key="card_prep"):
    render_card_header(4, "Preprocessing", "Configure imputation, scaling, and categorical encoding")
    candidate_feats = [c for c in df.columns if c != target]
    likely_ids = [
        c for c in candidate_feats
        if df[c].nunique(dropna=True) == len(df) and not pd.api.types.is_float_dtype(df[c])
    ]
    default_feats = [c for c in candidate_feats if c not in likely_ids] or candidate_feats
    feats = st.multiselect("Model Features", candidate_feats, default=default_feats)

    num_cols, cat_cols, typed_df = split_feature_types(df, feats) if feats else ([], [], pd.DataFrame())
    st.caption(f"Numerical ({len(num_cols)}): {', '.join(num_cols) or 'none'}")
    num_impute = st.selectbox("Numeric imputation", ["median", "mean", "most_frequent"])
    do_scale = st.checkbox("Scale numerical features", value=True)
    scaler_name = st.selectbox(
        "Scaler",
        ["StandardScaler", "MinMaxScaler", "RobustScaler"],
        disabled=not do_scale,
    )

    st.caption(f"Categorical ({len(cat_cols)}): {', '.join(cat_cols) or 'none'}")
    cat_impute = st.selectbox(
        "Categorical imputation",
        ["most_frequent", "constant"],
        format_func=lambda v: "Most frequent value" if v == "most_frequent" else "Fill with 'Missing'",
    )
    encoding = st.selectbox("Categorical encoding", ["One-Hot", "Ordinal"])

    prep_sig = (S.name, len(df), tuple(feats), num_impute, do_scale, scaler_name, cat_impute, encoding)
    if st.button("✅ Apply Preprocessing", type="primary", width="stretch"):
        try:
            preview_df = preview_preprocessed(
                typed_df, num_cols, cat_cols, num_impute, do_scale, scaler_name, cat_impute, encoding
            )
            S.prepped = prep_sig
            S.prep_preview = preview_df
        except Exception as exc:
            st.error(f"Preprocessing error: {exc}")

    if S.get("prepped") == prep_sig and "prep_preview" in S:
        st.success(f"Ready: {S.prep_preview.shape[1]} encoded model columns")
        st.dataframe(S.prep_preview, hide_index=True, width="stretch")

with c5.container(key="card_split"):
    render_card_header(5, "Train-Test Split", "Partition data for unbiased evaluation")
    test_pct = st.slider("Test split percentage", 10, 40, 20, step=5)
    seed = int(st.number_input("Random state seed", 0, 9999, 42))
    inferred = infer_problem_type(df[target])
    problem_type = st.radio(
        "Problem Type",
        ["Classification", "Regression"],
        index=0 if inferred == "Classification" else 1,
        horizontal=True,
    )
    is_cls = problem_type == "Classification"
    st.write(f"**{100 - test_pct}% Train** / **{test_pct}% Test**")

    split_sig = (S.name, len(df), target, test_pct, seed, is_cls)
    if st.button("✂️ Apply Train-Test Split", type="primary", width="stretch"):
        valid_rows = int(df[target].notna().sum())
        n_test = int(np.ceil(valid_rows * test_pct / 100.0))
        S.splitted = split_sig
        S.split_counts = (valid_rows - n_test, n_test)

    if S.get("splitted") == split_sig and "split_counts" in S:
        tr_n, te_n = S.split_counts
        st.success(f"{tr_n:,} train rows | {te_n:,} test rows")
        fig_sp = px.pie(
            names=["Train", "Test"],
            values=[tr_n, te_n],
            hole=0.62,
            color_discrete_sequence=[PALETTE[0], PALETTE[1]],
        )
        fig_sp.update_layout(margin=dict(l=4, r=4, t=8, b=8), legend=dict(orientation="h", y=-0.1))
        render_chart(st, fig_sp, height=200)

current_sig = (target, tuple(feats), num_impute, do_scale, scaler_name, cat_impute, encoding, test_pct, seed, is_cls)
if S.get("sig", current_sig) != current_sig:
    reset_training_state()

# ---------- Steps 6–7: Model Selection & Optimization ----------
m_left, m_right = tab_model.columns(2, gap="medium")

with m_left.container(key="card_model"):
    render_card_header(6, "Model Selection", "Choose an algorithm or benchmark all models")
    zoo = get_model_zoo(is_cls)
    chosen_algo = st.selectbox("Choose Algorithm", list(zoo))
    compare_all = st.checkbox("Compare all available algorithms", value=False)
    cv_folds = int(st.number_input("Cross-validation folds", min_value=3, max_value=10, value=3))

    if st.button("▶ Train Model", type="primary", width="stretch") or run_autopilot:
        reset_training_state()
        try:
            if run_autopilot:
                preferred = [
                    "Random Forest Classifier",
                    "Gradient Boosting Classifier",
                    "Logistic Regression",
                    "Decision Tree Classifier",
                    "Random Forest Regressor",
                    "Gradient Boosting Regressor",
                    "Ridge Regression",
                    "Linear Regression",
                    "XGBoost",
                    "LightGBM",
                ]
                selected = [m for m in preferred if m in zoo]
            elif compare_all:
                selected = list(zoo.keys())
            else:
                selected = [chosen_algo]

            progress = st.progress(0.0)
            with st.spinner("Training & cross-validating..."):
                runs, cfg, warns = train_models(
                    df=df,
                    target=target,
                    feats=feats,
                    num_impute=num_impute,
                    scale=do_scale,
                    scaler_name=scaler_name,
                    cat_impute=cat_impute,
                    encoding=encoding,
                    test_pct=test_pct,
                    seed=seed,
                    is_classification=is_cls,
                    folds=cv_folds,
                    selected_names=selected,
                    progress_cb=progress.progress,
                )
            for msg in warns:
                st.warning(msg)
            S.runs = runs
            S.cfg = cfg
            S.sig = current_sig
        except Exception as exc:
            st.error(f"Training failed: {exc}")

    if "runs" in S:
        base_keys = [k for k, v in S.runs.items() if v["base"] == k]
        top_base = max(base_keys, key=lambda k: S.runs[k]["cv"])
        top_metrics = S.runs[top_base]["test"]
        summary_lines = [f"<b>Algorithm:</b> {escape(top_base)}"]
        for metric_k, metric_v in list(top_metrics.items())[:4]:
            summary_lines.append(f"<b>{escape(metric_k)}:</b> {format_metric(metric_v, S.cfg['cls'])}")
        render_status_box("Training Completed!", "<br>".join(summary_lines), ready=True)
    else:
        render_status_box(
            "Ready to Train",
            "Select an algorithm (or check Compare All) and click <b>Train Model</b>.",
            ready=False,
        )

with m_right.container(key="card_opt"):
    render_card_header(7, "Model Optimization", "Hyperparameter tuning with GridSearchCV or RandomizedSearchCV")
    if "runs" not in S:
        render_status_box(
            "Waiting for Baseline Model",
            "Train at least one model on the left, then click <b>Run Optimization</b>.",
            ready=False,
        )
    else:
        cfg = S.cfg
        tunable = [k for k, v in S.runs.items() if v["base"] == k]
        best_idx = tunable.index(max(tunable, key=lambda k: S.runs[k]["cv"]))
        tune_target = st.selectbox("Model to Tune", tunable, index=best_idx)
        opt_tech = st.selectbox("Optimization Technique", ["Grid Search CV", "Random Search CV"])

        if run_autopilot:
            tune_target = tunable[best_idx]

        param_grid = get_model_zoo(cfg["cls"])[tune_target][1]
        combos = int(np.prod([len(v) for v in param_grid.values()])) if param_grid else 0
        with st.expander("View Hyperparameter Search Space"):
            if param_grid:
                st.json(param_grid)
                st.caption(f"{combos} parameter combinations × {cfg['folds']} folds")
            else:
                st.info("This baseline algorithm has no tunable grid parameters.")

        if st.button("✨ Run Optimization", type="primary", width="stretch") or run_autopilot:
            if param_grid:
                try:
                    with st.spinner(f"Optimizing {tune_target}..."):
                        res = optimize_model(S.runs, cfg, tune_target, opt_tech)
                    S.opt_result = res
                except Exception as exc:
                    st.error(f"Optimization failed: {exc}")
            elif not run_autopilot:
                st.warning(f"{tune_target} has no hyperparameters to search.")

        if "opt_result" in S:
            opt = S.opt_result
            cls_flag = cfg["cls"]
            cv_line = (
                f"CV improved: {opt['before_cv']:.4f} → <b>{opt['best_cv']:.4f}</b>"
                if opt["improved"]
                else f"Kept baseline (CV {opt['before_cv']:.4f}; best grid {opt['best_cv']:.4f})"
            )
            test_line = (
                f"Test {opt['primary_key']}: "
                f"{format_metric(opt['before_test'], cls_flag)} → "
                f"<b>{format_metric(opt['after_test'], cls_flag)}</b>"
            )
            render_status_box(
                "Best Parameters Found!" if opt["improved"] else "Optimization Checked",
                f"<code>{escape(str(opt['params']))}</code><br>{cv_line}<br>{test_line}",
                ready=True,
            )

if "runs" in S:
    base_models = [k for k, v in S.runs.items() if v["base"] == k]
    if len(base_models) > 1:
        with tab_model.container(key="card_leaderboard"):
            render_card_header("📊", "Model Comparison Leaderboard", "Cross-validation and holdout test scores across trained algorithms")
            is_cls_run = S.cfg["cls"]
            primary = "Accuracy" if is_cls_run else "R2"
            cmp_df = pd.DataFrame(
                [{"Model": k, "CV Score": S.runs[k]["cv"], **S.runs[k]["test"]} for k in base_models]
            ).sort_values("CV Score", ascending=False)
            fig_cmp = px.bar(
                cmp_df.sort_values(primary),
                x=primary,
                y="Model",
                orientation="h",
                color=primary,
                text_auto=".2%" if is_cls_run else ".3f",
                title=f"Holdout Test {primary} by Algorithm",
            )
            fig_cmp.update_layout(coloraxis_showscale=False)
            render_chart(st, fig_cmp, height=130 + 44 * len(cmp_df))
            fmt_cols = {c: ("{:.2%}" if is_cls_run else "{:,.3f}") for c in cmp_df.columns[1:]}
            st.dataframe(cmp_df.style.format(fmt_cols), hide_index=True, width="stretch")

# ---------- Step 8: Results Summary, Charts & Live Prediction ----------
if "runs" not in S:
    with tab_results.container(key="card_res_wait"):
        render_card_header(8, "Results Summary", "Performance metrics, visual diagnostics, and model downloads")
        render_status_box(
            "No Trained Model Yet",
            "Train a model in the <b>Model & Optimize</b> tab (or click <b>RUN AUTOPILOT</b> above) to view full results.",
            ready=False,
        )
    refresh_top_telemetry(df)
    update_sidebar(test_pct)
    st.stop()

cfg = S.cfg
is_cls_run = cfg["cls"]
board = pd.DataFrame(
    [{"Model": k, "CV Score": r["cv"], **r["test"]} for k, r in S.runs.items()]
).sort_values("CV Score", ascending=False)

with tab_results.container(key="card_results"):
    render_card_header(8, "Results Summary", "Evaluate your model and download reports or artifacts")
    model_names = list(board["Model"])
    default_name = S["opt_result"]["tuned_name"] if "opt_result" in S and S["opt_result"]["tuned_name"] in model_names else model_names[0]
    shown_model = st.selectbox("Inspected Model", model_names, index=model_names.index(default_name))
    res_metrics = S.runs[shown_model]["test"]
    primary_key = "Accuracy" if is_cls_run else "R2"
    primary_val = res_metrics[primary_key]
    tier = "Excellent Performance!" if primary_val >= 0.9 else "Good Performance!" if primary_val >= 0.75 else "Baseline Ready"

    r_left, r_right = st.columns([1.35, 1], gap="medium")
    with r_left:
        render_status_box(
            f"🏆 {tier}",
            f"<b>{escape(shown_model)}</b> achieved <b>{format_metric(primary_val, is_cls_run)}</b> {primary_key} on the holdout test split.",
            ready=True,
        )
        m_cols = st.columns(len(res_metrics))
        for box, (mk, mv) in zip(m_cols, res_metrics.items()):
            box.metric(mk, format_metric(mv, is_cls_run))

        formatted_metrics = {k: format_metric(v, is_cls_run) for k, v in res_metrics.items()}
        best_params = S["opt_result"]["params"] if "opt_result" in S else None
        html_bytes = build_html_report(
            dataset_name=S.name,
            target=cfg["target"],
            problem_type="Classification" if is_cls_run else "Regression",
            best_model=shown_model,
            metrics=formatted_metrics,
            leaderboard=board,
            best_params=best_params,
        )

        dl1, dl2, dl3 = st.columns(3)
        dl1.download_button(
            "📄 Download HTML Report",
            data=html_bytes,
            file_name="ml_autopilot_report.html",
            mime="text/html",
            width="stretch",
        )
        if has_reportlab():
            pdf_bytes = build_pdf_report(
                [f"Dataset: {S.name}", f"Target: {cfg['target']}", f"Selected Model: {shown_model}"],
                board,
            )
            dl2.download_button(
                "⬇ Download PDF Report",
                data=pdf_bytes,
                file_name="ml_autopilot_report.pdf",
                mime="application/pdf",
                width="stretch",
            )
        else:
            dl2.download_button(
                "📊 Download Leaderboard CSV",
                data=board.to_csv(index=False),
                file_name="model_leaderboard.csv",
                mime="text/csv",
                width="stretch",
            )

        model_buf = io.BytesIO()
        joblib.dump(
            {"pipeline": S.runs[shown_model]["pipe"], "features": cfg["feats"], "classes": cfg["classes"]},
            model_buf,
        )
        dl3.download_button(
            "💾 Download Model (.joblib)",
            data=model_buf.getvalue(),
            file_name="trained_model.joblib",
            width="stretch",
        )

    with r_right:
        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=max(primary_val, 0.0) * 100.0,
                title=dict(text=f"{primary_key} Score" if is_cls_run else "R² Score (×100)"),
                number=dict(suffix="%" if is_cls_run else "", valueformat=".1f"),
                gauge=dict(
                    axis=dict(range=[0, 100]),
                    bar=dict(color=AURORA_THEME["accent"]),
                    steps=[
                        dict(range=[0, 50], color="rgba(249,115,22,0.18)"),
                        dict(range=[50, 75], color="rgba(234,179,8,0.18)"),
                        dict(range=[75, 100], color="rgba(16,185,129,0.22)"),
                    ],
                ),
            )
        )
        gauge.update_layout(margin=dict(l=20, r=20, t=46, b=10))
        render_chart(r_right, gauge, height=260)

with tab_results.container(key="card_diagnostics"):
    render_card_header("📈", "Evaluation Diagnostics", "Confusion Matrix, ROC Curve, and Permutation Feature Importance")
    pipe = S.runs[shown_model]["pipe"]
    roc_fig = build_roc_fig(pipe, cfg)
    if roc_fig is not None:
        d1, d2, d3 = st.columns(3)
        render_chart(d1, build_confusion_or_scatter_fig(pipe, cfg), height=320)
        render_chart(d2, roc_fig, height=320)
        render_chart(d3, build_feature_importance_fig(pipe, cfg), height=320)
    else:
        d1, d2 = st.columns(2)
        render_chart(d1, build_confusion_or_scatter_fig(pipe, cfg), height=340)
        render_chart(d2, build_feature_importance_fig(pipe, cfg), height=340)

with tab_results.container(key="card_predict"):
    render_card_header("🎯", "Live Prediction", f"Test {shown_model} on custom inputs or a new dataset file")
    S.upload_key_prefix = "pred_"
    pred_file = st.file_uploader(
        "Upload a file for batch predictions (optional)",
        type=SUPPORTED_TYPES,
        key="pred_uploader",
    )
    try:
        if pred_file is not None:
            input_df = load_dataset_bytes(pred_file.name, pred_file.getvalue())
        else:
            cols_ui = st.columns(min(4, max(1, len(cfg["feats"]))))
            row_vals = {}
            for idx, feat in enumerate(cfg["feats"]):
                slot = cols_ui[idx % len(cols_ui)]
                if feat in all_nums:
                    med = float(np.nan_to_num(df[feat].median()))
                    row_vals[feat] = slot.number_input(feat, value=med, key=f"pred_val_{feat}")
                else:
                    opts = df[feat].dropna().unique().tolist()
                    row_vals[feat] = slot.selectbox(feat, opts, key=f"pred_val_{feat}")
            input_df = pd.DataFrame([row_vals])

        if st.button("🎯 Generate Prediction", type="primary"):
            cleaned_in = tidy_features(input_df[cfg["feats"]])
            preds = pipe.predict(cleaned_in)
            out_df = input_df.copy()
            out_df["prediction"] = np.array(cfg["classes"])[preds.astype(int)] if is_cls_run else preds
            if is_cls_run and hasattr(pipe, "predict_proba"):
                out_df["confidence"] = pipe.predict_proba(cleaned_in).max(axis=1).round(4)

            if len(out_df) == 1:
                conf_txt = f" (confidence: {out_df['confidence'].iloc[0]:.1%})" if "confidence" in out_df else ""
                st.success(f"**Predicted {cfg['target']}: {out_df['prediction'].iloc[0]}**{conf_txt}")
            st.dataframe(out_df, width="stretch", hide_index=True)
            st.download_button(
                "⬇ Download Predictions CSV",
                data=out_df.to_csv(index=False),
                file_name="predictions.csv",
                mime="text/csv",
            )
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")

refresh_top_telemetry(df)
update_sidebar(test_pct)

if run_autopilot and "runs" in S:
    elapsed = time.time() - autopilot_start
    auto_slot.success(f"⚡ AutoPilot finished in {elapsed:.1f}s — open **Results & Predict** to inspect your best model!")
    st.toast("AutoPilot complete!", icon="⚡")

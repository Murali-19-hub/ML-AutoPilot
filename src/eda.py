"""Data overview and interactive Exploratory Data Analysis (EDA) components."""

import pandas as pd
import plotly.express as px
import streamlit as st
from src.styles import PALETTE, render_chart


def summarize_dataframe(df: pd.DataFrame) -> dict[str, int | float]:
    """Compute high-level dataset summary statistics."""
    num_cols = df.select_dtypes("number").shape[1]
    cat_cols = df.shape[1] - num_cols
    missing_cells = int(df.isna().sum().sum())
    total_cells = max(1, df.shape[0] * df.shape[1])
    return {
        "rows": df.shape[0],
        "cols": df.shape[1],
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "missing": missing_cells,
        "missing_pct": round((missing_cells / total_cells) * 100, 2),
        "duplicates": int(df.duplicated().sum()),
        "memory_kb": round(df.memory_usage(deep=True).sum() / 1024, 1),
    }


def render_data_overview(df: pd.DataFrame) -> str:
    """Render Preview, Statistics, Missing Values, and Schema tabs; return selected target column."""
    tab_prev, tab_stats, tab_miss, tab_types = st.tabs(
        ["Preview", "Statistics", "Missing Values", "Schema"]
    )

    tab_prev.dataframe(df.head(12), width="stretch", height=260)

    stats_df = df.describe(include="all").T.astype(str)
    tab_stats.dataframe(stats_df, width="stretch", height=260)

    gaps = df.isna().sum()
    if gaps.sum() == 0:
        tab_miss.success("No missing values detected across any column.")
    else:
        miss_df = pd.DataFrame({"Column": gaps.index, "Missing": gaps.values}).sort_values("Missing", ascending=False)
        fig = px.bar(
            miss_df,
            x="Column",
            y="Missing",
            text="Missing",
            color="Missing",
            color_continuous_scale="Oranges",
            title="Missing values per column",
        )
        fig.update_layout(coloraxis_showscale=False, margin=dict(l=8, r=8, t=36, b=8))
        render_chart(tab_miss, fig, height=250)

    schema_df = pd.DataFrame(
        {
            "Column": df.columns,
            "Dtype": df.dtypes.astype(str).values,
            "Unique": [int(df[c].nunique()) for c in df.columns],
            "Missing": [int(df[c].isna().sum()) for c in df.columns],
        }
    )
    tab_types.dataframe(schema_df, width="stretch", hide_index=True, height=240)

    target = st.selectbox("Select Target Column (what to predict)", list(df.columns), index=df.shape[1] - 1)
    return target


def render_eda_panel(df: pd.DataFrame, target: str) -> None:
    """Render the visual EDA dashboard (3-panel visual overview + custom explorer + correlation)."""
    palette = PALETTE
    num_cols = df.select_dtypes("number").columns.tolist()
    feat_nums = [c for c in num_cols if c != target] or num_cols

    tab_dash, tab_explore, tab_corr = st.tabs(
        ["Visual Overview", "Custom Explorer", "Correlation Matrix"]
    )

    with tab_dash:
        c1, c2, c3 = st.columns(3)

        # Chart 1: Target distribution / rate donut
        counts = df[target].dropna().value_counts()
        if 1 <= len(counts) <= 10:
            fig_t = px.pie(
                names=counts.index.astype(str),
                values=counts.values,
                hole=0.64,
                color_discrete_sequence=palette,
                title=f"{target.replace('_', ' ').title()} Rate",
            )
            fig_t.update_traces(textinfo="none")
            minority_pct = counts.min() / max(1, counts.sum())
            fig_t.add_annotation(
                text=f"<b>{minority_pct:.1%}</b>",
                showarrow=False,
                font=dict(size=18),
            )
            fig_t.update_layout(
                margin=dict(l=4, r=4, t=40, b=4),
                legend=dict(orientation="h", y=-0.15, x=0.1),
            )
        else:
            fig_t = px.histogram(
                df,
                x=target,
                nbins=24,
                title=f"{target.replace('_', ' ').title()} Distribution",
            )
            fig_t.update_layout(margin=dict(l=4, r=4, t=40, b=4))
        render_chart(c1, fig_t, height=280)

        # Chart 2: Primary numeric feature histogram
        if feat_nums:
            dist_col = feat_nums[0]
            fig_d = px.histogram(
                df,
                x=dist_col,
                nbins=22,
                color_discrete_sequence=[palette[0]],
                title=f"{dist_col.replace('_', ' ').title()} Distribution",
            )
            fig_d.update_layout(margin=dict(l=4, r=4, t=40, b=4), showlegend=False)
            render_chart(c2, fig_d, height=280)
        else:
            c2.info("No numeric features available for histogram.")

        # Chart 3: Relationship scatter
        if len(feat_nums) >= 2:
            x_col = "income" if "income" in feat_nums else feat_nums[0]
            y_col = "loan_amount" if "loan_amount" in feat_nums else next(c for c in feat_nums if c != x_col)
            color_col = target if df[target].nunique() <= 10 else None
            fig_s = px.scatter(
                df,
                x=x_col,
                y=y_col,
                color=color_col,
                opacity=0.72,
                title=f"{x_col.replace('_', ' ').title()} vs {y_col.replace('_', ' ').title()}",
            )
            fig_s.update_layout(
                margin=dict(l=4, r=4, t=40, b=4),
                legend=dict(orientation="h", y=-0.2),
            )
            render_chart(c3, fig_s, height=280)
        else:
            c3.info("Need at least 2 numeric columns for scatter view.")

    with tab_explore:
        ex1, ex2 = st.columns(2)
        all_cols = [c for c in df.columns if c != target] or list(df.columns)
        dist_pick = ex1.selectbox("Histogram / Count column", all_cols, key="eda_dist_pick")
        if dist_pick in num_cols:
            fig_ex1 = px.histogram(
                df,
                x=dist_pick,
                color=target if df[target].nunique() <= 8 else None,
                nbins=25,
                marginal="box",
                title=f"Distribution of {dist_pick}",
            )
        else:
            vc = df[dist_pick].astype(str).value_counts().reset_index()
            vc.columns = [dist_pick, "count"]
            fig_ex1 = px.bar(vc, x=dist_pick, y="count", color=dist_pick, title=f"Counts of {dist_pick}")
        render_chart(ex1, fig_ex1, height=340)

        if len(feat_nums) >= 2:
            sc_cols = ex2.columns(2)
            x_pick = sc_cols[0].selectbox(
                "X axis",
                feat_nums,
                index=feat_nums.index("income") if "income" in feat_nums else 0,
                key="eda_x_pick",
            )
            y_pick = sc_cols[1].selectbox(
                "Y axis",
                feat_nums,
                index=feat_nums.index("loan_amount") if "loan_amount" in feat_nums else 1,
                key="eda_y_pick",
            )
            fig_ex2 = px.scatter(
                df,
                x=x_pick,
                y=y_pick,
                color=target if df[target].nunique() <= 10 else None,
                opacity=0.75,
                title=f"{x_pick} vs {y_pick}",
            )
            render_chart(ex2, fig_ex2, height=290)
        else:
            ex2.info("Select a dataset with 2+ numeric columns to plot feature relationships.")

    with tab_corr:
        if len(num_cols) >= 2:
            corr = df[num_cols].corr().round(2)
            fig_corr = px.imshow(
                corr,
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Numeric Feature Correlation Matrix",
            )
            render_chart(tab_corr, fig_corr, height=360)
        else:
            tab_corr.info("At least two numeric columns are required to compute correlations.")

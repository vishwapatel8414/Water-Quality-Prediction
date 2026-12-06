"""Streamlit Web Application for Water Quality Prediction and Analysis."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from src.ml_pipeline import (
    DISCLAIMER_TEXT,
    FEATURE_COLUMNS,
    FEATURE_METADATA,
    load_dataset,
    predict_sample,
    save_artifacts,
    train_and_evaluate,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "water_potability.csv"
MODEL_PATH = BASE_DIR / "models" / "best_water_quality_model.joblib"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"

# Configure page with clean Blue & White light layout
st.set_page_config(
    page_title="Water Quality Prediction & Analysis | AI Dashboard",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Modern Blue and White Theme CSS (clean light surfaces, rounded cards, subtle shadows, responsive)
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', 'Segoe UI', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        .stApp {
            background-color: #F8FAFC;
            color: #0F172A;
        }

        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1260px;
        }

        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }

        .sidebar-brand {
            background-color: #EFF6FF;
            border: 1px solid #DBEAFE;
            border-radius: 14px;
            padding: 1rem 1rem;
            margin-bottom: 1rem;
            display: flex;
            align-items: center;
            gap: 0.85rem;
        }

        .sidebar-logo {
            width: 44px;
            height: 44px;
            border-radius: 12px;
            background-color: #2563EB;
            color: #FFFFFF;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.4rem;
            flex-shrink: 0;
            box-shadow: 0 4px 10px rgba(37, 99, 235, 0.22);
        }

        .sidebar-title {
            font-size: 1rem;
            font-weight: 700;
            color: #1E3A8A;
            line-height: 1.25;
            margin: 0;
        }

        .sidebar-subtitle {
            font-size: 0.76rem;
            color: #475569;
            margin: 0.15rem 0 0 0;
        }

        .sidebar-nav-label {
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #64748B;
            margin: 0.25rem 0 0.5rem 0.25rem;
        }

        /* Active sidebar radio highlight in Blue */
        section[data-testid="stSidebar"] div[role="radiogroup"] {
            gap: 0.35rem;
        }

        section[data-testid="stSidebar"] div[role="radiogroup"] label {
            background-color: #FFFFFF;
            border: 1px solid transparent;
            border-radius: 10px;
            padding: 0.55rem 0.85rem;
            transition: background-color 0.15s ease, border-color 0.15s ease;
            margin: 0 !important;
        }

        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
            background-color: #F1F5F9;
        }

        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
            background-color: #2563EB !important;
            border-color: #1D4ED8 !important;
            box-shadow: 0 3px 10px rgba(37, 99, 235, 0.2);
        }

        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {
            color: #FFFFFF !important;
            font-weight: 600 !important;
        }

        section[data-testid="stSidebar"] div[role="radiogroup"] label p {
            color: #334155;
            font-size: 0.92rem;
            font-weight: 500;
        }

        .sidebar-status-card {
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #2563EB;
            border-radius: 10px;
            padding: 0.85rem 0.95rem;
            margin-top: 0.75rem;
            font-size: 0.84rem;
            color: #334155;
        }

        /* Top Hero & Section Headers */
        .hero-card {
            background-color: #FFFFFF;
            border: 1px solid #DBEAFE;
            border-left: 6px solid #2563EB;
            border-radius: 16px;
            padding: 1.5rem 1.75rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
        }

        .hero-badge {
            display: inline-block;
            background-color: #EFF6FF;
            color: #1D4ED8;
            border: 1px solid #BFDBFE;
            font-size: 0.76rem;
            font-weight: 700;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            margin-bottom: 0.65rem;
            letter-spacing: 0.02em;
        }

        .hero-card h1 {
            margin: 0;
            font-size: 1.75rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.25;
        }

        .hero-card p {
            margin: 0.5rem 0 0 0;
            font-size: 0.98rem;
            color: #475569;
            line-height: 1.55;
        }

        .section-header {
            font-size: 1.15rem;
            font-weight: 700;
            color: #1E3A8A;
            margin: 0.25rem 0 0.75rem 0;
            display: flex;
            align-items: center;
            gap: 0.45rem;
        }

        /* Metric & Analytics Cards */
        .metric-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid #2563EB;
            border-radius: 14px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.75rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
        }

        .metric-card-teal {
            border-top-color: #0284C7;
        }

        .metric-label {
            font-size: 0.82rem;
            color: #64748B;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            margin-bottom: 0.3rem;
        }

        .metric-value {
            font-size: 1.5rem;
            color: #0F172A;
            font-weight: 700;
            line-height: 1.2;
        }

        .metric-sub {
            font-size: 0.78rem;
            color: #475569;
            margin-top: 0.25rem;
        }

        .model-mini-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 1.1rem 1.2rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
            margin-bottom: 0.75rem;
        }

        .model-mini-card-best {
            background-color: #F8FAFF;
            border: 1.5px solid #2563EB;
            box-shadow: 0 4px 14px rgba(37, 99, 235, 0.09);
        }

        .best-pill {
            display: inline-block;
            background-color: #2563EB;
            color: #FFFFFF;
            font-size: 0.72rem;
            font-weight: 700;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            margin-left: 0.4rem;
            vertical-align: middle;
        }

        /* Prediction Result Cards */
        .result-potable {
            background-color: #EFF6FF;
            border: 1.5px solid #3B82F6;
            border-left: 6px solid #2563EB;
            border-radius: 14px;
            padding: 1.35rem 1.5rem;
            color: #1E3A8A;
            box-shadow: 0 4px 14px rgba(37, 99, 235, 0.08);
        }

        .result-non-potable {
            background-color: #F8FAFC;
            border: 1.5px solid #93C5FD;
            border-left: 6px solid #1E40AF;
            border-radius: 14px;
            padding: 1.35rem 1.5rem;
            color: #0F172A;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
        }

        .disclaimer-box {
            background-color: #FFFBEB;
            border: 1px solid #FDE68A;
            border-left: 5px solid #D97706;
            border-radius: 10px;
            padding: 0.95rem 1.15rem;
            color: #78350F;
            font-size: 0.92rem;
            margin-top: 1rem;
        }

        .info-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 1.25rem 1.4rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
            margin-bottom: 1rem;
        }

        /* Primary Blue Buttons */
        div.stButton > button[kind="primary"],
        div[data-testid="stFormSubmitButton"] > button {
            background-color: #2563EB !important;
            border-color: #2563EB !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
            font-size: 1.02rem !important;
            padding: 0.65rem 1.25rem !important;
            border-radius: 10px !important;
            box-shadow: 0 4px 12px rgba(37, 99, 235, 0.22);
        }

        div.stButton > button[kind="primary"]:hover,
        div[data-testid="stFormSubmitButton"] > button:hover {
            background-color: #1D4ED8 !important;
            border-color: #1D4ED8 !important;
        }

        /* Responsive adjustments for smaller screens */
        @media (max-width: 768px) {
            .block-container {
                padding-left: 1rem;
                padding-right: 1rem;
                padding-top: 1rem;
            }
            .hero-card {
                padding: 1.1rem 1.15rem;
            }
            .hero-card h1 {
                font-size: 1.35rem;
            }
            .metric-value {
                font-size: 1.25rem;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)

sns.set_theme(style="whitegrid")
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["grid.color"] = "#E2E8F0"


@st.cache_data
def get_dataset() -> pd.DataFrame:
    return load_dataset(DATA_PATH)


@st.cache_resource
def get_model_and_metadata():
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        df = get_dataset()
        results = train_and_evaluate(df)
        save_artifacts(results, MODEL_PATH, METADATA_PATH)

    model = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return model, metadata


def render_metric_card(
    label: str, value: str, teal: bool = False, subtitle: str | None = None
) -> None:
    cls = "metric-card metric-card-teal" if teal else "metric-card"
    sub_html = f'<div class="metric-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f'<div class="{cls}">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f"{sub_html}"
        f"</div>",
        unsafe_allow_html=True,
    )


def _plot_potability_distribution(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6, 4.1))
    counts = df["Potability"].value_counts().sort_index()
    pcts = (counts / len(df) * 100).round(2)
    bars = ax.bar(
        ["Non-Potable (0)", "Potable (1)"],
        counts.values,
        color=["#60A5FA", "#2563EB"],
        width=0.52,
    )
    for bar, cnt, pct in zip(bars, counts.values, pcts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 30,
            f"{cnt:,} ({pct}%)",
            ha="center",
            fontweight="bold",
            color="#0F172A",
            fontsize=9.5,
        )
    ax.set_title("Potability Class Distribution", fontweight="bold", color="#1E3A8A", pad=10)
    ax.set_ylabel("Sample Count")
    ax.set_ylim(0, max(counts.values) * 1.16)
    st.pyplot(fig)
    plt.close(fig)


def _plot_missing_values(df: pd.DataFrame) -> None:
    missing_df = pd.DataFrame({
        "Missing_Count": df.isnull().sum(),
        "Missing_Pct": (df.isnull().mean() * 100).round(2),
    })
    missing_only = missing_df[missing_df["Missing_Count"] > 0].sort_values("Missing_Count")
    fig, ax = plt.subplots(figsize=(6, 4.1))
    bars = ax.barh(missing_only.index, missing_only["Missing_Count"], color="#2563EB", height=0.5)
    for bar, pct in zip(bars, missing_only["Missing_Pct"]):
        ax.text(
            bar.get_width() + 15,
            bar.get_y() + bar.get_height() / 2,
            f"{int(bar.get_width())} ({pct}%)",
            va="center",
            color="#0F172A",
            fontsize=9.5,
        )
    ax.set_title("Missing Values by Feature", fontweight="bold", color="#1E3A8A", pad=10)
    ax.set_xlabel("Missing Value Count")
    ax.set_xlim(0, missing_only["Missing_Count"].max() * 1.30)
    st.pyplot(fig)
    plt.close(fig)


def render_dashboard_page(df: pd.DataFrame, metadata: dict) -> None:
    """Render the main overview dashboard with dynamic dataset & model metrics."""
    st.markdown(
        """
        <div class="hero-card">
            <span class="hero-badge">VOIS AICTE INTERNSHIP MAJOR PROJECT • AI ANALYTICS DASHBOARD</span>
            <h1>💧 Water Quality Prediction & Analysis</h1>
            <p>
                An interactive Machine Learning screening dashboard built on the official
                <strong>water_potability.csv</strong> dataset. Explore physicochemical water parameters,
                compare Scikit-learn classification pipelines, and run real-time potability predictions.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    total_rows = int(df.shape[0])
    total_features = int(df.shape[1] - 1)
    total_missing = int(df.isnull().sum().sum())
    missing_cols = int((df.isnull().sum() > 0).sum())
    potable_count = int((df["Potability"] == 1).sum())
    non_potable_count = int((df["Potability"] == 0).sum())
    potable_pct = (potable_count / total_rows) * 100
    non_potable_pct = (non_potable_count / total_rows) * 100

    comparison_df = pd.DataFrame(metadata["comparison_table"])
    best_name = metadata["best_model_name"]
    best_row = comparison_df[comparison_df["Model"] == best_name].iloc[0]

    # Dynamic Dataset & Model KPI Row
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card(
            "Total Samples",
            f"{total_rows:,}",
            subtitle=f"Duplicates: {int(df.duplicated().sum())}",
        )
    with c2:
        render_metric_card(
            "Water Features",
            f"{total_features}",
            teal=True,
            subtitle="Physicochemical inputs",
        )
    with c3:
        render_metric_card(
            "Missing Values",
            f"{total_missing:,}",
            subtitle=f"Across {missing_cols} columns (median imputed)",
        )
    with c4:
        render_metric_card(
            "Potable / Non-Potable",
            f"{potable_pct:.1f}% / {non_potable_pct:.1f}%",
            teal=True,
            subtitle=f"{potable_count:,} Potable | {non_potable_count:,} Non-Potable",
        )

    c5, c6, c7, c8 = st.columns(4)
    with c5:
        render_metric_card("Best ML Model", best_name, subtitle="Selected by F1-Score")
    with c6:
        render_metric_card(
            "Test Accuracy",
            f"{best_row['Accuracy'] * 100:.2f}%",
            teal=True,
            subtitle=f"Test samples: {metadata['split_info']['test_rows']}",
        )
    with c7:
        render_metric_card("Test F1-Score", f"{best_row['F1-Score']:.4f}", subtitle="Balanced evaluation metric")
    with c8:
        render_metric_card(
            "Precision / Recall",
            f"{best_row['Precision']:.2f} / {best_row['Recall']:.2f}",
            teal=True,
            subtitle="Potable (1) class metrics",
        )

    st.markdown('<div class="section-header">📊 Dataset & Model Snapshot</div>', unsafe_allow_html=True)

    col_left, col_right = st.columns(2)
    with col_left:
        with st.container(border=True):
            st.markdown("#### Target Class Balance")
            st.caption("Distribution of Non-Potable (0) vs Potable (1) water samples in the official dataset.")
            _plot_potability_distribution(df)

    with col_right:
        with st.container(border=True):
            st.markdown("#### Missing Values Breakdown")
            st.caption("Missing entries handled inside Scikit-learn pipelines using training-set medians.")
            _plot_missing_values(df)

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        with st.container(border=True):
            st.markdown("#### Model Performance Comparison")
            st.caption("Test-set Accuracy, Precision, Recall, and F1-Score across all three pipelines.")
            melted = comparison_df.melt(id_vars="Model", var_name="Metric", value_name="Score")
            fig, ax = plt.subplots(figsize=(6.4, 4.0))
            sns.barplot(
                data=melted,
                x="Model",
                y="Score",
                hue="Metric",
                palette=["#1E40AF", "#2563EB", "#60A5FA", "#93C5FD"],
                ax=ax,
            )
            ax.set_title("Model Comparison on Stratified Test Set", fontweight="bold", color="#1E3A8A")
            ax.set_ylim(0, 0.85)
            ax.set_xlabel("")
            plt.xticks(rotation=8)
            st.pyplot(fig)
            plt.close(fig)

    with col_m2:
        with st.container(border=True):
            st.markdown("#### Key Influential Water Parameters")
            st.caption("Feature importance scores from the best tree-based Random Forest model.")
            rf_fi = pd.Series(metadata["feature_importances"]["Random Forest Classifier"]).sort_values(ascending=True)
            fig, ax = plt.subplots(figsize=(6.4, 4.0))
            rf_fi.plot(kind="barh", color="#2563EB", ax=ax)
            ax.set_title("Random Forest Feature Importance", fontweight="bold", color="#1E3A8A")
            ax.set_xlabel("Importance Score")
            st.pyplot(fig)
            plt.close(fig)

    with st.expander("📋 Preview Official Dataset & Summary Statistics", expanded=False):
        tab_p1, tab_p2 = st.tabs(["Sample Records (First 10 Rows)", "Statistical Summary"])
        with tab_p1:
            st.dataframe(df.head(10), width="stretch")
        with tab_p2:
            st.dataframe(df.describe().T.round(4), width="stretch")

    st.markdown(
        f'<div class="disclaimer-box"><strong>Water Safety Disclaimer:</strong> {DISCLAIMER_TEXT}</div>',
        unsafe_allow_html=True,
    )


def render_prediction_page(df: pd.DataFrame, model, metadata: dict) -> None:
    st.markdown(
        """
        <div class="hero-card">
            <span class="hero-badge">REAL-TIME SCREENING TOOL</span>
            <h1>🧪 Water Potability Prediction</h1>
            <p>
                Enter all 9 physicochemical water quality measurements below and click
                <strong>Predict Water Potability</strong> to classify the sample as
                <strong>Potable (1)</strong> or <strong>Non-Potable (0)</strong>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "sample_inputs" not in st.session_state:
        st.session_state["sample_inputs"] = {
            col: float(FEATURE_METADATA[col]["default"]) for col in FEATURE_COLUMNS
        }
    if "preset_version" not in st.session_state:
        st.session_state["preset_version"] = 0

    # Optional quick sample loader from actual official dataset rows (no fake data)
    with st.expander("📂 Load a Real Sample Row from Official Dataset (Optional)", expanded=False):
        col_s1, col_s2, col_s3 = st.columns(3)
        if col_s1.button("Load Median Baseline Values", width="stretch"):
            st.session_state["sample_inputs"] = {
                col: round(float(df[col].median()), 4) for col in FEATURE_COLUMNS
            }
            st.session_state["preset_version"] += 1
        if col_s2.button("Load Complete Non-Potable Row", width="stretch"):
            sample_0 = df[df["Potability"] == 0].dropna().iloc[0]
            st.session_state["sample_inputs"] = {
                col: round(float(sample_0[col]), 4) for col in FEATURE_COLUMNS
            }
            st.session_state["preset_version"] += 1
        if col_s3.button("Load Complete Potable Row", width="stretch"):
            sample_1 = df[df["Potability"] == 1].dropna().iloc[0]
            st.session_state["sample_inputs"] = {
                col: round(float(sample_1[col]), 4) for col in FEATURE_COLUMNS
            }
            st.session_state["preset_version"] += 1

    version = st.session_state["preset_version"]
    with st.container(border=True):
        st.markdown('<div class="section-header">⚙️ Water Quality Input Parameters</div>', unsafe_allow_html=True)
        with st.form("prediction_form"):
            cols = st.columns(3)
            user_inputs: dict[str, float] = {}
            for idx, feat in enumerate(FEATURE_COLUMNS):
                meta = FEATURE_METADATA[feat]
                default_val = st.session_state["sample_inputs"][feat]
                with cols[idx % 3]:
                    user_inputs[feat] = st.number_input(
                        label=f"{meta['label']} ({meta['unit']})",
                        min_value=float(meta["min"]),
                        max_value=float(meta["max"]),
                        value=float(default_val),
                        step=float(meta["step"]),
                        format="%.2f",
                        help=meta["help"],
                        key=f"input_{feat}_{version}",
                    )

            st.markdown("<div style='height: 0.4rem;'></div>", unsafe_allow_html=True)
            submitted = st.form_submit_button("🔍 Predict Water Potability", type="primary", width="stretch")

    if submitted:
        st.session_state["sample_inputs"] = dict(user_inputs)
        result = predict_sample(model, user_inputs)
        pred = result["prediction"]
        potable_pct = result["potable_probability"] * 100
        non_potable_pct = result["non_potable_probability"] * 100

        st.markdown('<div class="section-header">📌 Prediction Result</div>', unsafe_allow_html=True)
        if pred == 1:
            st.markdown(
                f"""
                <div class="result-potable">
                    <h3 style="margin:0; color:#1D4ED8;">✅ Classification: Potable (1)</h3>
                    <p style="margin:0.45rem 0 0 0; font-size:0.98rem;">
                        The model classifies these readings under the <strong>Potable (1)</strong> category.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="result-non-potable">
                    <h3 style="margin:0; color:#1E40AF;">⚠️ Classification: Non-Potable (0)</h3>
                    <p style="margin:0.45rem 0 0 0; font-size:0.98rem;">
                        The model classifies these readings under the <strong>Non-Potable (0)</strong> category.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height: 0.65rem;'></div>", unsafe_allow_html=True)
        c_conf1, c_conf2, c_conf3 = st.columns(3)
        with c_conf1:
            render_metric_card("Potable (1) Confidence", f"{potable_pct:.2f}%")
            st.progress(min(max(result["potable_probability"], 0.0), 1.0))
        with c_conf2:
            render_metric_card("Non-Potable (0) Confidence", f"{non_potable_pct:.2f}%", teal=True)
            st.progress(min(max(result["non_potable_probability"], 0.0), 1.0))
        with c_conf3:
            render_metric_card("Model Pipeline Used", metadata["best_model_name"], subtitle="Median imputation included")

        st.markdown(
            f'<div class="disclaimer-box"><strong>Water Safety Disclaimer:</strong> {DISCLAIMER_TEXT}</div>',
            unsafe_allow_html=True,
        )


def render_eda_page(df: pd.DataFrame) -> None:
    st.markdown(
        """
        <div class="hero-card">
            <span class="hero-badge">EXPLORATORY DATA ANALYSIS</span>
            <h1>📈 Dataset Exploration & Visualizations</h1>
            <p>
                Visual analysis of <strong>data/water_potability.csv</strong> covering class balance,
                missing data patterns, feature distributions, correlations, and comparisons between
                Potable (1) and Non-Potable (0) samples.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Total Samples", f"{df.shape[0]:,}")
    with c2:
        render_metric_card("Total Features", f"{df.shape[1] - 1}", teal=True)
    with c3:
        render_metric_card("Duplicate Rows", f"{df.duplicated().sum()}")
    with c4:
        missing_cols = int((df.isnull().sum() > 0).sum())
        render_metric_card("Columns with Missing", f"{missing_cols}", teal=True)

    tab1, tab2, tab3 = st.tabs([
        "📊 Class Balance & Missing Values",
        "📉 Distributions & Correlation",
        "⚖️ Potable vs Non-Potable Comparison",
    ])

    with tab1:
        col_a, col_b = st.columns(2)
        with col_a:
            with st.container(border=True):
                st.markdown("#### Potability Class Distribution")
                _plot_potability_distribution(df)

        with col_b:
            with st.container(border=True):
                st.markdown("#### Missing Values Visualization")
                _plot_missing_values(df)

    with tab2:
        col_c, col_d = st.columns(2)
        with col_c:
            with st.container(border=True):
                st.markdown("#### pH Distribution")
                fig, ax = plt.subplots(figsize=(6.2, 4.6))
                sns.histplot(df["ph"].dropna(), bins=30, kde=True, color="#2563EB", ax=ax)
                ax.axvline(
                    df["ph"].median(),
                    color="#1E3A8A",
                    linestyle="--",
                    linewidth=1.8,
                    label=f"Median = {df['ph'].median():.2f}",
                )
                ax.set_title("pH Distribution", fontweight="bold", color="#1E3A8A")
                ax.set_xlabel("pH")
                ax.legend()
                st.pyplot(fig)
                plt.close(fig)

        with col_d:
            with st.container(border=True):
                st.markdown("#### Correlation Heatmap")
                fig, ax = plt.subplots(figsize=(7.2, 5.2))
                sns.heatmap(
                    df.corr(numeric_only=True),
                    annot=True,
                    fmt=".2f",
                    cmap="Blues",
                    linewidths=0.4,
                    ax=ax,
                )
                ax.set_title("Correlation Heatmap", fontweight="bold", color="#1E3A8A")
                st.pyplot(fig)
                plt.close(fig)

        with st.container(border=True):
            st.markdown("#### Water Quality Features Distribution (All 9 Features)")
            fig, axes = plt.subplots(3, 3, figsize=(13, 9))
            axes = axes.flatten()
            for idx, col in enumerate(FEATURE_COLUMNS):
                sns.histplot(df[col].dropna(), bins=25, kde=True, color="#2563EB", ax=axes[idx])
                axes[idx].set_title(col, fontweight="bold", fontsize=10, color="#1E3A8A")
                axes[idx].set_xlabel("")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    with tab3:
        with st.container(border=True):
            st.markdown("#### Interactive Feature Comparison")
            selected_feat = st.selectbox("Select a Feature for Detailed Comparison", FEATURE_COLUMNS, index=0)
            fig_single, ax_s = plt.subplots(figsize=(7.5, 4.2))
            sns.boxplot(
                data=df,
                x="Potability",
                y=selected_feat,
                hue="Potability",
                palette={0: "#93C5FD", 1: "#2563EB"},
                legend=False,
                ax=ax_s,
            )
            ax_s.set_xticks([0, 1])
            ax_s.set_xticklabels(["Non-Potable (0)", "Potable (1)"])
            ax_s.set_title(f"{selected_feat}: Non-Potable (0) vs Potable (1)", fontweight="bold", color="#1E3A8A")
            st.pyplot(fig_single)
            plt.close(fig_single)

        with st.container(border=True):
            st.markdown("#### All 9 Features Comparison (Non-Potable vs Potable)")
            fig, axes = plt.subplots(3, 3, figsize=(13, 9.5))
            axes = axes.flatten()
            for idx, col in enumerate(FEATURE_COLUMNS):
                sns.boxplot(
                    data=df,
                    x="Potability",
                    y=col,
                    hue="Potability",
                    palette={0: "#93C5FD", 1: "#2563EB"},
                    legend=False,
                    ax=axes[idx],
                )
                axes[idx].set_xticks([0, 1])
                axes[idx].set_xticklabels(["0", "1"])
                axes[idx].set_title(col, fontweight="bold", fontsize=10, color="#1E3A8A")
                axes[idx].set_xlabel("Potability")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)


def render_evaluation_page(metadata: dict) -> None:
    st.markdown(
        """
        <div class="hero-card">
            <span class="hero-badge">MODEL BENCHMARKING & EXPLAINABILITY</span>
            <h1>🎯 Model Evaluation & Feature Importance</h1>
            <p>
                Side-by-side comparison of <strong>Logistic Regression</strong>,
                <strong>Decision Tree Classifier</strong>, and <strong>Random Forest Classifier</strong>
                evaluated on the stratified test set using Accuracy, Precision, Recall, F1-Score,
                and Confusion Matrices.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    comparison_df = pd.DataFrame(metadata["comparison_table"])
    best_name = metadata["best_model_name"]
    best_row = comparison_df[comparison_df["Model"] == best_name].iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Best Selected Model", best_name, teal=True)
    with c2:
        render_metric_card("Best Test Accuracy", f"{best_row['Accuracy'] * 100:.2f}%")
    with c3:
        render_metric_card("Best Test F1-Score", f"{best_row['F1-Score']:.4f}", teal=True)
    with c4:
        split = metadata["split_info"]
        render_metric_card("Train / Test Split", f"{split['train_rows']} / {split['test_rows']}")

    st.markdown('<div class="section-header">🏆 Individual Model Scorecards</div>', unsafe_allow_html=True)
    card_cols = st.columns(len(comparison_df))
    for idx, row in comparison_df.iterrows():
        is_best = row["Model"] == best_name
        card_cls = "model-mini-card model-mini-card-best" if is_best else "model-mini-card"
        pill = '<span class="best-pill">BEST</span>' if is_best else ""
        with card_cols[idx]:
            st.markdown(
                f"""
                <div class="{card_cls}">
                    <div style="font-weight:700; color:#0F172A; font-size:1rem; margin-bottom:0.55rem;">
                        {row['Model']}{pill}
                    </div>
                    <div style="display:grid; grid-template-columns:1fr 1fr; gap:0.4rem; font-size:0.86rem;">
                        <div><span style="color:#64748B;">Accuracy:</span> <strong>{row['Accuracy']:.4f}</strong></div>
                        <div><span style="color:#64748B;">Precision:</span> <strong>{row['Precision']:.4f}</strong></div>
                        <div><span style="color:#64748B;">Recall:</span> <strong>{row['Recall']:.4f}</strong></div>
                        <div><span style="color:#64748B;">F1-Score:</span> <strong style="color:#2563EB;">{row['F1-Score']:.4f}</strong></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with st.container(border=True):
        st.markdown("#### Model Comparison Table (Real Test Set Results)")
        st.dataframe(comparison_df, width="stretch", hide_index=True)

    col_left, col_right = st.columns(2)
    with col_left:
        with st.container(border=True):
            st.markdown("#### Metrics Comparison Chart")
            melted = comparison_df.melt(id_vars="Model", var_name="Metric", value_name="Score")
            fig, ax = plt.subplots(figsize=(7, 4.5))
            sns.barplot(
                data=melted,
                x="Model",
                y="Score",
                hue="Metric",
                palette=["#1E40AF", "#2563EB", "#60A5FA", "#93C5FD"],
                ax=ax,
            )
            ax.set_title("Model Performance Comparison", fontweight="bold", color="#1E3A8A")
            ax.set_ylim(0, 0.85)
            ax.set_xlabel("")
            plt.xticks(rotation=10)
            st.pyplot(fig)
            plt.close(fig)

    with col_right:
        with st.container(border=True):
            st.markdown("#### Confusion Matrix")
            selected_model = st.selectbox(
                "Inspect Confusion Matrix & Classification Report",
                comparison_df["Model"].tolist(),
            )
            cm = np.array(metadata["confusion_matrices"][selected_model])
            fig, ax = plt.subplots(figsize=(5.5, 3.8))
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                cbar=False,
                xticklabels=["Predicted 0", "Predicted 1"],
                yticklabels=["Actual 0", "Actual 1"],
                ax=ax,
            )
            ax.set_title(f"Confusion Matrix — {selected_model}", fontweight="bold", color="#1E3A8A")
            st.pyplot(fig)
            plt.close(fig)

    with st.container(border=True):
        st.markdown(f"#### Classification Report — {selected_model}")
        report_df = pd.DataFrame(metadata["classification_reports"][selected_model]).T.round(4)
        st.dataframe(report_df, width="stretch")

    st.markdown('<div class="section-header">🌿 Feature Importance (Tree-Based Models)</div>', unsafe_allow_html=True)
    fi_dict = metadata["feature_importances"]
    col_f1, col_f2 = st.columns(2)
    for col_ui, (m_name, color) in zip(
        [col_f1, col_f2],
        [("Decision Tree Classifier", "#60A5FA"), ("Random Forest Classifier", "#2563EB")],
    ):
        if m_name in fi_dict:
            fi_series = pd.Series(fi_dict[m_name]).sort_values(ascending=True)
            with col_ui:
                with st.container(border=True):
                    fig, ax = plt.subplots(figsize=(6.5, 4.2))
                    fi_series.plot(kind="barh", color=color, ax=ax)
                    ax.set_title(f"{m_name} Feature Importance", fontweight="bold", color="#1E3A8A")
                    ax.set_xlabel("Importance Score")
                    st.pyplot(fig)
                    plt.close(fig)


def render_about_page(df: pd.DataFrame | None = None, metadata: dict | None = None) -> None:
    st.markdown(
        """
        <div class="hero-card">
            <span class="hero-badge">PROJECT DOCUMENTATION</span>
            <h1>ℹ️ About Project & Methodology</h1>
            <p>
                <strong>Water Quality Prediction and Analysis using Machine Learning</strong> —
                VOIS AICTE Internship Major Project (Batch 2: 2026–2027).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_o1, col_o2 = st.columns(2)
    with col_o1:
        st.markdown(
            """
            <div class="info-card">
                <h4 style="margin-top:0; color:#1E3A8A;">🎯 Project Objective</h4>
                <p style="color:#334155; margin-bottom:0;">
                    Build an end-to-end supervised Machine Learning classification system that analyzes
                    9 chemical, physical, and treatment-related water parameters to classify samples as
                    <strong>Potable (1)</strong> or <strong>Non-Potable (0)</strong>, while addressing real-world
                    missing data and class imbalance without data leakage.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_o2:
        best_model_text = metadata["best_model_name"] if metadata else "Random Forest Classifier"
        st.markdown(
            f"""
            <div class="info-card">
                <h4 style="margin-top:0; color:#1E3A8A;">⚙️ ML Workflow Summary</h4>
                <ul style="color:#334155; margin-bottom:0; padding-left:1.15rem;">
                    <li>Stratified 80/20 Train-Test Split (<code>random_state=42</code>)</li>
                    <li>Median Imputation inside Scikit-learn <code>Pipeline</code></li>
                    <li>Balanced class weights (<code>class_weight="balanced"</code>)</li>
                    <li>Best model saved with <strong>Joblib</strong>: <strong>{best_model_text}</strong></li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.container(border=True):
        st.markdown("#### 🧬 Official Dataset Features (`data/water_potability.csv`)")
        feature_rows = []
        for col in FEATURE_COLUMNS:
            meta = FEATURE_METADATA[col]
            missing_cnt = int(df[col].isnull().sum()) if df is not None else 0
            median_val = round(float(df[col].median()), 2) if df is not None else meta["default"]
            feature_rows.append({
                "Feature": col,
                "Label": meta["label"],
                "Unit": meta["unit"],
                "Dataset Median": median_val,
                "Missing Count": missing_cnt,
                "Description": meta["help"],
            })
        st.dataframe(pd.DataFrame(feature_rows), width="stretch", hide_index=True)

    with st.container(border=True):
        st.markdown("#### 🛠️ Technologies Used")
        tech_items = [
            ("Python", "Core programming language"),
            ("Pandas & NumPy", "Data cleaning & numerical analysis"),
            ("Matplotlib & Seaborn", "Exploratory charts & heatmaps"),
            ("Scikit-learn", "Pipelines, imputation, scaling & ML models"),
            ("Joblib", "Saving trained model & pipeline"),
            ("Jupyter Notebook", "Step-by-step documented experiments"),
            ("Streamlit", "Interactive Blue & White web dashboard"),
        ]
        t_cols = st.columns(4)
        for idx, (name, desc) in enumerate(tech_items):
            with t_cols[idx % 4]:
                render_metric_card(name, "Used", teal=(idx % 2 == 1), subtitle=desc)

    with st.container(border=True):
        st.markdown("#### ⚠️ Honest Project Limitations")
        st.markdown(
            """
            - **Moderate Predictive Accuracy:** The 9 physical and chemical features overlap substantially between Potable and Non-Potable samples in this dataset.
            - **No Microbiological or Heavy-Metal Indicators:** Real drinking water safety depends on bacteria (*E. coli*, coliforms), viruses, heavy metals (lead, arsenic), and toxic contaminants not present in `water_potability.csv`.
            - **Missing Values Imputation:** `Sulfate`, `ph`, and `Trihalomethanes` contain missing values imputed using training-set medians.
            """
        )

    st.markdown(
        f'<div class="disclaimer-box"><strong>Important Water Safety Disclaimer:</strong> {DISCLAIMER_TEXT}</div>',
        unsafe_allow_html=True,
    )


def main() -> None:
    df = get_dataset()
    model, metadata = get_model_and_metadata()

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-logo">💧</div>
                <div>
                    <div class="sidebar-title">AquaML Analytics</div>
                    <div class="sidebar-subtitle">Water Quality Prediction</div>
                </div>
            </div>
            <div class="sidebar-nav-label">Navigation</div>
            """,
            unsafe_allow_html=True,
        )

        page = st.radio(
            "Select Section",
            [
                "Dashboard",
                "Prediction",
                "Exploratory Data Analysis (EDA)",
                "Model Evaluation",
                "About Project",
            ],
            label_visibility="collapsed",
        )

        comparison_df = pd.DataFrame(metadata["comparison_table"])
        best_name = metadata["best_model_name"]
        best_row = comparison_df[comparison_df["Model"] == best_name].iloc[0]

        st.markdown(
            f"""
            <div class="sidebar-status-card">
                <div style="font-weight:700; color:#1E3A8A; margin-bottom:0.35rem;">Active ML Pipeline</div>
                <div><strong>Model:</strong> {best_name}</div>
                <div><strong>Test Accuracy:</strong> {best_row['Accuracy'] * 100:.2f}%</div>
                <div><strong>Test F1-Score:</strong> {best_row['F1-Score']:.4f}</div>
                <div><strong>Dataset Rows:</strong> {df.shape[0]:,}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if page == "Dashboard":
        render_dashboard_page(df, metadata)
    elif page == "Prediction":
        render_prediction_page(df, model, metadata)
    elif page == "Exploratory Data Analysis (EDA)":
        render_eda_page(df)
    elif page == "Model Evaluation":
        render_evaluation_page(metadata)
    else:
        render_about_page(df, metadata)


if __name__ == "__main__":
    main()

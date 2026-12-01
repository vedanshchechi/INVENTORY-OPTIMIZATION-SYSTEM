"""
Supply Chain Inventory Optimization and Intelligence Platform.

Main Streamlit Application Entry Point.
"""

from pathlib import Path
import streamlit as st
import pandas as pd

from src.data_loader import InventoryItemSchema, load_inventory_data
from src.inventory_analysis import perform_abc_analysis, perform_xyz_analysis
from src.reorder_engine import ReorderRecommendationEngine

st.set_page_config(
    page_title="Supply Chain Inventory Optimization",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling for modern executive dashboard appearance
st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.3rem;
        font-weight: 800;
        color: #0F172A;
        margin-bottom: 0.2rem;
        letter-spacing: -0.02em;
    }
    .main-subtitle {
        font-size: 1.05rem;
        color: #475569;
        margin-bottom: 1.5rem;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 18px 20px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .kpi-label {
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        color: #64748B;
        letter-spacing: 0.05em;
    }
    .kpi-value {
        font-size: 1.85rem;
        font-weight: 700;
        color: #0F172A;
        margin-top: 4px;
    }
    .kpi-delta {
        font-size: 0.82rem;
        margin-top: 4px;
        font-weight: 500;
    }
    .flow-step {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 12px 14px;
        margin-bottom: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def load_and_enrich_dataset(file_source=None) -> pd.DataFrame:
    """Load, validate, and enrich inventory dataset with baseline supply chain models."""
    df = load_inventory_data(file_source)

    # Calculate EOQ, Safety Stock, and ROP
    engine = ReorderRecommendationEngine(service_level=0.95)
    df = engine.evaluate_portfolio(df)

    # Calculate ABC and XYZ segmentations
    if "abc_class" not in df.columns:
        df = perform_abc_analysis(df)
    if "xyz_class" not in df.columns:
        df = perform_xyz_analysis(df)
    if "abc_xyz" not in df.columns:
        df["abc_xyz"] = df["abc_class"].astype(str) + df["xyz_class"].astype(str)

    return df


def main():
    # -------------------------------------------------------------
    # Sidebar: Data Ingestion & File Upload
    # -------------------------------------------------------------
    st.sidebar.title("📦 Data Configuration")
    st.sidebar.markdown("Upload inventory parameters or use benchmark data.")

    uploaded_file = st.sidebar.file_uploader(
        "Upload Custom Inventory CSV",
        type=["csv"],
        help="Upload single consolidated CSV with unit costs, demand, lead times, and current stock.",
    )

    if uploaded_file is not None:
        try:
            with st.spinner("Processing uploaded inventory dataset..."):
                inventory_df = load_and_enrich_dataset(uploaded_file)
                st.session_state["inventory_df"] = inventory_df
                st.sidebar.success(f"Loaded {len(inventory_df)} SKUs from uploaded file.")
        except Exception as e:
            st.sidebar.error(f"Error loading uploaded file: {e}")
            if "inventory_df" not in st.session_state:
                inventory_df = load_and_enrich_dataset(None)
                st.session_state["inventory_df"] = inventory_df
    else:
        if "inventory_df" not in st.session_state:
            with st.spinner("Loading benchmark supply chain dataset..."):
                inventory_df = load_and_enrich_dataset(None)
                st.session_state["inventory_df"] = inventory_df
        else:
            inventory_df = st.session_state["inventory_df"]

    # -------------------------------------------------------------
    # Header & Operational KPI Metric Cards
    # -------------------------------------------------------------
    st.markdown('<div class="main-title">📦 Supply Chain Inventory Optimization Platform</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="main-subtitle">Enterprise stochastic replenishment, Wilson lot-sizing, and ABC-XYZ portfolio stratification.</div>',
        unsafe_allow_html=True,
    )

    total_skus = len(inventory_df)
    total_valuation = float(inventory_df["current_inventory_value"].sum())
    crit_stockouts = int(inventory_df["stock_status"].isin(["CRITICAL_STOCKOUT", "CRITICAL STOCKOUT", "BELOW_SAFETY_STOCK"]).sum())
    annual_savings = float(inventory_df["annual_cost_savings"].sum())

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Total SKUs Monitored</div>
                <div class="kpi-value">{total_skus:,}</div>
                <div class="kpi-delta" style="color: #2563EB;">Active Catalog Positions</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Total Inventory Valuation</div>
                <div class="kpi-value">${total_valuation:,.0f}</div>
                <div class="kpi-delta" style="color: #64748B;">Total Capital Tied Up</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Critical Stockout Alerts</div>
                <div class="kpi-value" style="color: {'#EF4444' if crit_stockouts > 0 else '#10B981'};">{crit_stockouts}</div>
                <div class="kpi-delta" style="color: #EF4444;">Immediate PO Needed</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Projected Annual Savings</div>
                <div class="kpi-value" style="color: #10B981;">${annual_savings:,.0f}</div>
                <div class="kpi-delta" style="color: #10B981;">Via EOQ Lot-Sizing</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    st.divider()

    # -------------------------------------------------------------
    # Architecture Overview & Functional Capabilities
    # -------------------------------------------------------------
    left_col, right_col = st.columns([3, 2])

    with left_col:
        st.subheader("System Architecture & Mathematical Pipeline")
        st.markdown(
            """
            This platform automates multi-echelon inventory control by replacing static heuristic rules
            with mathematically rigorous stochastic supply chain models:
            """
        )

        st.markdown(
            """
            ```mermaid
            graph LR
                A[Raw Multi-Table Ingestion<br/>Sales, Snapshots, SKUs] --> B[Data Cleansing & Validation<br/>Casing, Imputation, Boundary Checks]
                B --> C[ABC-XYZ Stratification<br/>Pareto Value & Demand Volatility]
                C --> D[Stochastic Safety Stock<br/>Gaussian Lead-Time Convolution]
                D --> E[Wilson EOQ Lot-Sizing<br/>Trade-off Curve Optimization]
                E --> F[Discrete Event Simulation<br/>Monte Carlo 180-Day Trajectory]
            ```
            """
        )

        st.subheader("Dataset Summary by Category")
        cat_summary = (
            inventory_df.groupby("category")
            .agg(
                SKUs=("sku_id", "count"),
                Total_Value=("current_inventory_value", "sum"),
                Avg_Daily_Demand=("avg_daily_demand", "mean"),
                Avg_Lead_Time=("avg_lead_time_days", "mean"),
            )
            .reset_index()
        )
        cat_summary["Total_Value"] = cat_summary["Total_Value"].apply(lambda v: f"${v:,.2f}")
        cat_summary["Avg_Daily_Demand"] = cat_summary["Avg_Daily_Demand"].round(1)
        cat_summary["Avg_Lead_Time"] = cat_summary["Avg_Lead_Time"].round(1)
        st.dataframe(cat_summary, use_container_width=True, hide_index=True)

    with right_col:
        st.subheader("Platform Capabilities Overview")
        st.markdown(
            """
            <div class="flow-step">
                <strong>📈 1. Operational Overview (Dashboard)</strong><br/>
                3x3 ABC-XYZ segmentation heatmaps, stock health breakdown, and prioritized action lists.
            </div>
            <div class="flow-step">
                <strong>🔬 2. SKU Deep-Dive & Sensitivity (Inventory Analysis)</strong><br/>
                Continuous service level sliders, dynamic Gaussian demand distributions, and Wilson EOQ trade-off curves.
            </div>
            <div class="flow-step">
                <strong>🎲 3. Executive Optimization & Simulation (Recommendations)</strong><br/>
                Baseline vs. optimal procurement order registers, one-click CSV export, and 180-day Monte Carlo discrete-event trajectory simulations.
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.info("👉 Use the sidebar to navigate to **Dashboard**, **Inventory Analysis**, or **Recommendations**.")


if __name__ == "__main__":
    main()

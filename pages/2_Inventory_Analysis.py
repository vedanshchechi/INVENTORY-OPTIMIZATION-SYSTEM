"""
Page 2: SKU Deep-Dive & Sensitivity Analysis.

Features:
- SKU selection dropdown
- Interactive slider for Service Level (80.0% to 99.9%) updating Safety Stock and ROP in real time
- Plotly dual-axis/density chart: Demand Probability Distribution vs. Reorder Thresholds
- Interactive Total Cost Curve: Holding, Ordering, and Total Cost vs. Order Quantity with EOQ highlight
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats
import streamlit as st

from src.data_loader import load_inventory_data
from src.eoq import calculate_eoq, generate_cost_curve_data
from src.inventory_analysis import perform_abc_analysis, perform_xyz_analysis
from src.reorder_engine import ReorderRecommendationEngine
from src.safety_stock import calculate_reorder_point, calculate_safety_stock, get_z_factor

st.set_page_config(page_title="SKU Deep-Dive & Sensitivity", page_icon="🔬", layout="wide")


def get_shared_inventory_data() -> pd.DataFrame:
    if "inventory_df" in st.session_state and st.session_state["inventory_df"] is not None:
        return st.session_state["inventory_df"]

    df = load_inventory_data(None)
    engine = ReorderRecommendationEngine(service_level=0.95)
    df = engine.evaluate_portfolio(df)
    if "abc_class" not in df.columns:
        df = perform_abc_analysis(df)
    if "xyz_class" not in df.columns:
        df = perform_xyz_analysis(df)
    if "abc_xyz" not in df.columns:
        df["abc_xyz"] = df["abc_class"].astype(str) + df["xyz_class"].astype(str)

    st.session_state["inventory_df"] = df
    return df


df = get_shared_inventory_data()

st.title("🔬 SKU Deep-Dive & Sensitivity Analysis")
st.markdown("Analyze stochastic demand distributions, dynamic service level sensitivities, and lot-sizing cost trade-offs.")

# -------------------------------------------------------------
# Controls: SKU Selector & Service Level Slider
# -------------------------------------------------------------
ctrl_c1, ctrl_c2 = st.columns([2, 2])

with ctrl_c1:
    sku_labels = [f"{row['sku_id']} | {row['category']} (Stock: {row['current_stock']:,})" for _, row in df.iterrows()]
    selected_label = st.selectbox("Select SKU Position:", options=sku_labels)
    selected_sku_id = selected_label.split(" | ")[0]
    sku = df[df["sku_id"] == selected_sku_id].iloc[0]

with ctrl_c2:
    sl_input = st.slider(
        "Target Cycle Service Level (%)",
        min_value=80.0,
        max_value=99.9,
        value=95.0,
        step=0.1,
        help="Probability of zero stockouts during supplier lead time.",
    )
    service_level = sl_input / 100.0

# -------------------------------------------------------------
# Real-Time Mathematical Computations for Selected SKU
# -------------------------------------------------------------
z_val = get_z_factor(service_level)
dynamic_ss = calculate_safety_stock(
    avg_demand=sku["avg_daily_demand"],
    std_demand=sku["demand_std_dev"],
    avg_lead_time=sku["avg_lead_time_days"],
    std_lead_time=sku.get("lead_time_std_dev", 0.5),
    service_level=service_level,
)
dynamic_rop = calculate_reorder_point(sku["avg_daily_demand"], sku["avg_lead_time_days"], dynamic_ss)

# Top Metric Cards for Selected SKU
m1, m2, m3, m4, m5, m6 = st.columns(6)
m1.metric("Unit Cost", f"${sku['unit_cost']:,.2f}")
m2.metric("Current Stock", f"{int(sku['current_stock']):,} units")
m3.metric("Demand CV", f"{sku['demand_cv']:.2f}", help="Volatility: sigma / mu")
m4.metric("Dynamic Safety Stock", f"{dynamic_ss:,} units", delta=f"Z={z_val:.2f}")
m5.metric("Dynamic ROP", f"{dynamic_rop:,} units", help="(Lead Time * Demand) + SS")
m6.metric("Optimal EOQ", f"{int(sku['eoq']):,} units")

st.divider()

# -------------------------------------------------------------
# Row: Dual-Axis Probability Distribution vs Reorder Thresholds
# and Interactive Cost Trade-Off Curve
# -------------------------------------------------------------
chart_c1, chart_c2 = st.columns([1, 1])

with chart_c1:
    st.subheader("Demand Probability Distribution & Thresholds")
    st.caption("Gaussian probability density of lead-time demand with dynamic safety buffer and ROP.")

    # Parameters for lead-time demand distribution
    lt_mean_demand = sku["avg_daily_demand"] * sku["avg_lead_time_days"]
    lt_std_demand = np.sqrt(
        (sku["avg_lead_time_days"] * (sku["demand_std_dev"] ** 2))
        + ((sku["avg_daily_demand"] ** 2) * (sku.get("lead_time_std_dev", 0.5) ** 2))
    )

    x_min = max(0.0, lt_mean_demand - 3.8 * lt_std_demand)
    x_max = max(dynamic_rop * 1.3, lt_mean_demand + 3.8 * lt_std_demand)
    x_grid = np.linspace(x_min, x_max, 300)
    pdf_grid = stats.norm.pdf(x_grid, loc=lt_mean_demand, scale=lt_std_demand)

    fig_dist = go.Figure()

    # Normal PDF curve
    fig_dist.add_trace(
        go.Scatter(
            x=x_grid,
            y=pdf_grid,
            mode="lines",
            name="Demand Density during Lead Time",
            line=dict(color="#2563EB", width=3),
            fill="tozeroy",
            fillcolor="rgba(37, 99, 235, 0.12)",
        )
    )

    # Shaded Stockout Tail (x > dynamic_rop)
    x_tail = x_grid[x_grid >= dynamic_rop]
    if len(x_tail) > 0:
        pdf_tail = stats.norm.pdf(x_tail, loc=lt_mean_demand, scale=lt_std_demand)
        fig_dist.add_trace(
            go.Scatter(
                x=x_tail,
                y=pdf_tail,
                mode="lines",
                name="Stockout Exposure Zone",
                line=dict(color="#EF4444", width=2),
                fill="tozeroy",
                fillcolor="rgba(239, 68, 68, 0.35)",
            )
        )

    # Vertical reference lines
    fig_dist.add_vline(
        x=lt_mean_demand,
        line_dash="dot",
        line_color="#64748B",
        annotation_text=f"Expected Demand: {lt_mean_demand:.0f}",
        annotation_position="top left",
    )
    fig_dist.add_vline(
        x=dynamic_rop,
        line_dash="dash",
        line_color="#10B981",
        annotation_text=f"ROP: {dynamic_rop} (SL: {sl_input:.1f}%)",
        annotation_position="top right",
    )

    fig_dist.update_layout(
        template="plotly_white",
        height=420,
        xaxis_title="Cumulative Lead Time Demand (Units)",
        yaxis_title="Probability Density",
        margin=dict(t=30, b=20, l=40, r=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_dist, use_container_width=True)

with chart_c2:
    st.subheader("Wilson EOQ Cost Trade-off Curve")
    st.caption("Convex cost curves balancing annual ordering expenses against capital carrying charges.")

    q_vals, o_costs, h_costs, t_costs = generate_cost_curve_data(
        annual_demand=sku["annual_demand"],
        ordering_cost=sku["ordering_cost"],
        holding_cost_per_unit=sku["annual_holding_cost_per_unit"],
        optimal_q=sku["eoq"],
        points=120,
    )

    fig_cost = go.Figure()
    fig_cost.add_trace(
        go.Scatter(
            x=q_vals,
            y=o_costs,
            mode="lines",
            name="Annual Ordering Cost (S * D / Q)",
            line=dict(color="#F59E0B", dash="dot", width=2),
        )
    )
    fig_cost.add_trace(
        go.Scatter(
            x=q_vals,
            y=h_costs,
            mode="lines",
            name="Annual Holding Cost (H * Q / 2)",
            line=dict(color="#3B82F6", dash="dash", width=2),
        )
    )
    fig_cost.add_trace(
        go.Scatter(
            x=q_vals,
            y=t_costs,
            mode="lines",
            name="Total Inventory Cost",
            line=dict(color="#10B981", width=3.5),
        )
    )

    # Highlight Optimal EOQ
    fig_cost.add_vline(
        x=sku["eoq"],
        line_dash="solid",
        line_color="#10B981",
        annotation_text=f"EOQ Minimum: {int(sku['eoq'])} units",
        annotation_position="top right",
    )

    # Highlight Legacy Quantity if available
    legacy_qty = sku.get("current_reorder_qty", None)
    if legacy_qty and legacy_qty > 0 and legacy_qty != sku["eoq"]:
        fig_cost.add_vline(
            x=legacy_qty,
            line_dash="dot",
            line_color="#EF4444",
            annotation_text=f"Legacy Batch: {int(legacy_qty)}",
            annotation_position="bottom right",
        )

    fig_cost.update_layout(
        template="plotly_white",
        height=420,
        xaxis_title="Replenishment Order Quantity (Q)",
        yaxis_title="Annual Operational Cost ($)",
        margin=dict(t=30, b=20, l=40, r=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_cost, use_container_width=True)

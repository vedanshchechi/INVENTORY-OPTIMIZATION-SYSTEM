"""
Page 3: Executive Optimization & Monte Carlo Simulation.

Features:
- Executive Summary: Total Baseline Cost vs. Optimized Cost with dynamic dollar savings
- Filterable comparison data table: Current Order Qty vs. Recommended EOQ, Safety Stock, ROP
- "Export Recommendations to CSV" button
- Monte Carlo Simulation Viewer:
  - Trigger 180-day discrete-event simulation
  - Plotly time-series comparing Daily Stock Levels for Baseline Policy vs. Optimized Policy
  - Side-by-side metric comparison: Realized Service Level (Fill Rate %) and Total Operating Cost
"""

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import pandas as pd

from src.data_loader import load_inventory_data
from src.inventory_analysis import perform_abc_analysis, perform_xyz_analysis
from src.optimization import evaluate_cost_optimization
from src.reorder_engine import ReorderRecommendationEngine
from src.simulation import compare_policies, simulate_inventory_policy

st.set_page_config(page_title="Executive Recommendations & Simulation", page_icon="🎯", layout="wide")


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


raw_df = get_shared_inventory_data()
df = evaluate_cost_optimization(raw_df)

st.title("🎯 Executive Optimization & Monte Carlo Simulation")
st.markdown("Cost savings realization, multi-item replenishment recommendations, and stochastic trajectory simulation.")

# -------------------------------------------------------------
# 1. Executive Summary: Baseline vs Optimized Cost & Savings
# -------------------------------------------------------------
st.subheader("Executive Cost Optimization Summary")

total_baseline_cost = float(df["baseline_total_cost"].sum())
total_optimized_cost = float(df["optimized_total_cost"].sum())
total_annual_savings = float(df["annual_cost_savings"].sum())
savings_pct = (total_annual_savings / total_baseline_cost * 100.0) if total_baseline_cost > 0 else 0.0
total_wc_reduction = float(df["working_capital_reduction"].sum())

k1, k2, k3, k4 = st.columns(4)
k1.metric(
    label="Baseline Operating Cost",
    value=f"${total_baseline_cost:,.0f}",
    help="Annual holding and ordering cost under current legacy batch quantities.",
)
k2.metric(
    label="Optimized Annual Cost",
    value=f"${total_optimized_cost:,.0f}",
    delta=f"-${total_annual_savings:,.0f}",
    delta_color="inverse",
    help="Projected annual operating cost using Wilson EOQ lot sizes.",
)
k3.metric(
    label="Projected Annual Savings",
    value=f"${total_annual_savings:,.0f}",
    delta=f"{savings_pct:.1f}% Reduction",
    delta_color="normal",
    help="Net annual cost savings across the entire portfolio.",
)
k4.metric(
    label="Working Capital Freed",
    value=f"${total_wc_reduction:,.0f}",
    delta=f"{total_wc_reduction / max(1.0, df['baseline_cycle_working_capital'].sum()) * 100.0:.1f}% Capital",
    delta_color="normal",
    help="Reduction in average cycle stock investment capital.",
)

st.divider()

# -------------------------------------------------------------
# 2. Filterable Comparison Data Table & CSV Export
# -------------------------------------------------------------
st.subheader("📋 Replenishment Policy & Lot-Sizing Schedule")

filter_col1, filter_col2, filter_col3 = st.columns([1, 1, 1])

with filter_col1:
    cat_options = ["All Categories"] + sorted(list(df["category"].dropna().unique()))
    selected_cat = st.selectbox("Filter Category:", options=cat_options)

with filter_col2:
    status_options = ["All Items", "Action Required Only", "Overstocked Only"]
    selected_status = st.selectbox("Filter Stock Status:", options=status_options)

with filter_col3:
    sort_by = st.selectbox(
        "Sort By:",
        options=["Annual Savings ($)", "Recommended Order Cost ($)", "Unit Cost ($)", "Current Stock"],
    )

display_df = df.copy()

if selected_cat != "All Categories":
    display_df = display_df[display_df["category"] == selected_cat]

if selected_status == "Action Required Only":
    display_df = display_df[
        display_df["stock_status"].isin(["CRITICAL_STOCKOUT", "CRITICAL STOCKOUT", "BELOW_SAFETY_STOCK", "REORDER_NOW", "REORDER NOW"])
    ]
elif selected_status == "Overstocked Only":
    display_df = display_df[display_df["stock_status"] == "OVERSTOCKED"]

sort_mapping = {
    "Annual Savings ($)": "annual_cost_savings",
    "Recommended Order Cost ($)": "recommended_order_cost",
    "Unit Cost ($)": "unit_cost",
    "Current Stock": "current_stock",
}
display_df = display_df.sort_values(by=sort_mapping[sort_by], ascending=False)

table_cols = [
    "sku_id",
    "category",
    "unit_cost",
    "current_reorder_qty",
    "eoq",
    "safety_stock",
    "reorder_point",
    "recommended_order_qty",
    "recommended_order_cost",
    "annual_cost_savings",
    "stock_status",
]

st.dataframe(
    display_df[table_cols],
    use_container_width=True,
    hide_index=True,
    column_config={
        "unit_cost": st.column_config.NumberColumn(label="Unit Cost", format="$%.2f"),
        "current_reorder_qty": st.column_config.NumberColumn(label="Current Order Qty"),
        "eoq": st.column_config.NumberColumn(label="Recommended EOQ"),
        "safety_stock": st.column_config.NumberColumn(label="Safety Stock"),
        "reorder_point": st.column_config.NumberColumn(label="Reorder Point (ROP)"),
        "recommended_order_qty": st.column_config.NumberColumn(label="Order Now Qty"),
        "recommended_order_cost": st.column_config.NumberColumn(label="Order Cost", format="$%.2f"),
        "annual_cost_savings": st.column_config.NumberColumn(label="Annual Savings", format="$%.2f"),
        "stock_status": st.column_config.TextColumn(label="Status"),
    },
)

# Export Recommendations to CSV Button
csv_data = display_df[table_cols].to_csv(index=False).encode("utf-8")
st.download_button(
    label="📥 Export Recommendations to CSV",
    data=csv_data,
    file_name="inventory_optimization_recommendations.csv",
    mime="text/csv",
    help="Download table as a CSV file.",
)

st.divider()

# -------------------------------------------------------------
# 3. Monte Carlo Simulation Viewer (180-Day Horizon)
# -------------------------------------------------------------
st.subheader("🎲 Monte Carlo Simulation Viewer: Baseline vs. Optimized Policy")
st.markdown(
    "Simulate a 180-day discrete-event stochastic inventory trajectory to benchmark fill rates, "
    "stockouts, and operational cash flows under legacy vs. optimal replenishment rules."
)

sim_col1, sim_col2, sim_col3 = st.columns([2, 1, 1])

with sim_col1:
    sku_sim_options = [f"{row['sku_id']} | {row['category']} (EOQ: {row['eoq']:,})" for _, row in df.iterrows()]
    selected_sim_label = st.selectbox("Select SKU to Simulate:", options=sku_sim_options)
    sim_sku_id = selected_sim_label.split(" | ")[0]
    sim_sku = df[df["sku_id"] == sim_sku_id].iloc[0]

with sim_col2:
    sim_days = st.slider("Simulation Horizon (Days):", min_value=60, max_value=365, value=180, step=15)

with sim_col3:
    sim_seed = st.number_input("Random Seed:", min_value=1, max_value=9999, value=42, step=1)

trigger_sim = st.button("🚀 Run Monte Carlo Simulation", type="primary")

if trigger_sim or f"sim_executed_{sim_sku_id}" in st.session_state:
    st.session_state[f"sim_executed_{sim_sku_id}"] = True

    sim_params = {
        "avg_daily_demand": float(sim_sku["avg_daily_demand"]),
        "demand_std_dev": float(sim_sku["demand_std_dev"]),
        "avg_lead_time": float(sim_sku["avg_lead_time_days"]),
        "lead_time_std_dev": float(sim_sku.get("lead_time_std_dev", 0.5)),
        "unit_cost": float(sim_sku["unit_cost"]),
        "holding_cost_rate": float(sim_sku["holding_cost_rate"]),
        "ordering_cost": float(sim_sku["ordering_cost"]),
        "current_reorder_qty": float(sim_sku["current_reorder_qty"]),
        "naive_reorder_point": float(sim_sku["avg_daily_demand"] * sim_sku["avg_lead_time_days"]),
        "eoq": float(sim_sku["eoq"]),
        "optimal_reorder_point": float(sim_sku["reorder_point"]),
        "days": sim_days,
        "seed": sim_seed,
        "service_level": 0.95,
    }

    # Run policy comparison
    comp_df = compare_policies(sim_params)

    # Run individual simulations to plot daily stock trajectory
    df_base = simulate_inventory_policy(
        avg_daily_demand=sim_params["avg_daily_demand"],
        demand_std_dev=sim_params["demand_std_dev"],
        avg_lead_time=sim_params["avg_lead_time"],
        lead_time_std_dev=sim_params["lead_time_std_dev"],
        initial_stock=sim_params["naive_reorder_point"] + sim_params["current_reorder_qty"],
        order_qty=sim_params["current_reorder_qty"],
        reorder_point=sim_params["naive_reorder_point"],
        unit_cost=sim_params["unit_cost"],
        holding_cost_rate=sim_params["holding_cost_rate"],
        ordering_cost=sim_params["ordering_cost"],
        days=sim_days,
        seed=sim_seed,
    )

    df_opt = simulate_inventory_policy(
        avg_daily_demand=sim_params["avg_daily_demand"],
        demand_std_dev=sim_params["demand_std_dev"],
        avg_lead_time=sim_params["avg_lead_time"],
        lead_time_std_dev=sim_params["lead_time_std_dev"],
        initial_stock=sim_params["optimal_reorder_point"] + sim_params["eoq"],
        order_qty=sim_params["eoq"],
        reorder_point=sim_params["optimal_reorder_point"],
        unit_cost=sim_params["unit_cost"],
        holding_cost_rate=sim_params["holding_cost_rate"],
        ordering_cost=sim_params["ordering_cost"],
        days=sim_days,
        seed=sim_seed,
    )

    # ---------------------------------------------------------
    # Side-by-Side Metric Comparison Cards
    # ---------------------------------------------------------
    st.markdown("#### Side-by-Side Performance Comparison")
    pol_a = comp_df.loc["Policy A (Legacy)"]
    pol_b = comp_df.loc["Policy B (Optimal)"]

    sc1, sc2, sc3, sc4 = st.columns(4)

    fill_rate_delta = pol_b["service_level_realized_pct"] - pol_a["service_level_realized_pct"]
    sc1.metric(
        label="Service Level (Fill Rate %)",
        value=f"{pol_b['service_level_realized_pct']:.1f}%",
        delta=f"{fill_rate_delta:+.1f}% vs Legacy ({pol_a['service_level_realized_pct']:.1f}%)",
        delta_color="normal",
    )

    cost_diff = pol_a["cumulative_total_cost"] - pol_b["cumulative_total_cost"]
    sc2.metric(
        label="Total Simulated Operating Cost",
        value=f"${pol_b['cumulative_total_cost']:,.2f}",
        delta=f"-${cost_diff:,.2f} vs Legacy ({pol_a['cumulative_total_cost']:,.2f})",
        delta_color="inverse",
    )

    stockout_diff = pol_a["total_stockout_days"] - pol_b["total_stockout_days"]
    sc3.metric(
        label="Stockout Days",
        value=f"{pol_b['total_stockout_days']} days",
        delta=f"-{stockout_diff} days vs Legacy ({pol_a['total_stockout_days']} days)",
        delta_color="inverse",
    )

    lost_sales_diff = pol_a["total_lost_sales_units"] - pol_b["total_lost_sales_units"]
    sc4.metric(
        label="Lost Sales Units",
        value=f"{pol_b['total_lost_sales_units']:.0f} units",
        delta=f"-{lost_sales_diff:.0f} units vs Legacy",
        delta_color="inverse",
    )

    # ---------------------------------------------------------
    # Plotly Time-Series Tracking Daily Stock Levels
    # ---------------------------------------------------------
    st.markdown("#### Daily Stock Trajectory Time-Series")
    fig_sim = go.Figure()

    # Baseline trajectory
    fig_sim.add_trace(
        go.Scatter(
            x=df_base["day"],
            y=df_base["inventory_level"],
            mode="lines",
            name="Policy A (Legacy Heuristic)",
            line=dict(color="#EF4444", width=2, dash="dash"),
        )
    )

    # Optimal trajectory
    fig_sim.add_trace(
        go.Scatter(
            x=df_opt["day"],
            y=df_opt["inventory_level"],
            mode="lines",
            name="Policy B (Optimal EOQ & ROP)",
            line=dict(color="#10B981", width=3),
        )
    )

    # Reference ROP line for Optimal
    fig_sim.add_hline(
        y=sim_params["optimal_reorder_point"],
        line_dash="dot",
        line_color="#10B981",
        annotation_text=f"Optimal ROP: {int(sim_params['optimal_reorder_point'])}",
        annotation_position="bottom right",
    )

    fig_sim.update_layout(
        template="plotly_white",
        height=450,
        xaxis_title="Simulation Day",
        yaxis_title="On-Hand Inventory Level (Units)",
        margin=dict(t=20, b=20, l=40, r=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_sim, use_container_width=True)

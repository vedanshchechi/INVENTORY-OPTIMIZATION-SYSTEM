"""
Page 1: Operational Overview Dashboard.

Features:
- Category & ABC-XYZ segment multiselect filtering
- Plotly 3x3 Heatmap of ABC-XYZ distribution (Counts & Valuation)
- Donut chart of Inventory Health distribution
- "Action Required" urgent replenishment register with badge indicators
"""

from pathlib import Path
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import pandas as pd

from src.data_loader import load_inventory_data
from src.inventory_analysis import generate_abc_xyz_summary, perform_abc_analysis, perform_xyz_analysis
from src.reorder_engine import ReorderRecommendationEngine

st.set_page_config(page_title="Operational Dashboard", page_icon="📊", layout="wide")

# Ensure session state is initialized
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

st.title("📊 Operational Overview & Inventory Health")
st.markdown("Monitor inventory valuations, urgent replenishment priorities, and portfolio stratification.")

# -------------------------------------------------------------
# Sidebar Filters
# -------------------------------------------------------------
st.sidebar.header("Filter Portfolio")
categories = sorted(list(df["category"].dropna().unique()))
selected_categories = st.sidebar.multiselect(
    "Product Categories",
    options=categories,
    default=categories,
    help="Filter items by product category",
)

segments = sorted(list(df["abc_xyz"].dropna().unique()))
selected_segments = st.sidebar.multiselect(
    "ABC-XYZ Segments",
    options=segments,
    default=segments,
    help="Filter items by ABC Pareto and XYZ Volatility segments",
)

search_sku = st.sidebar.text_input("Search SKU ID or Name", "")

# Apply filters
filtered_df = df[
    df["category"].isin(selected_categories) & df["abc_xyz"].isin(selected_segments)
]
if search_sku:
    filtered_df = filtered_df[
        filtered_df["sku_id"].str.contains(search_sku, case=False)
        | filtered_df.get("sku_name", pd.Series("")).str.contains(search_sku, case=False)
    ]

# Summary KPI ribbon
s1, s2, s3, s4 = st.columns(4)
s1.metric("Filtered SKUs", f"{len(filtered_df):,}")
s2.metric("Filtered Valuation", f"${filtered_df['current_inventory_value'].sum():,.0f}")
urgent_items = filtered_df[
    filtered_df["stock_status"].isin(["CRITICAL_STOCKOUT", "CRITICAL STOCKOUT", "BELOW_SAFETY_STOCK", "REORDER_NOW", "REORDER NOW"])
]
s3.metric("Urgent Actions Required", len(urgent_items))
s4.metric("Immediate Order Budget", f"${filtered_df['recommended_order_cost'].sum():,.0f}")

st.divider()

# -------------------------------------------------------------
# Row 1: 3x3 Heatmap & Inventory Health Donut Chart
# -------------------------------------------------------------
col_heat, col_donut = st.columns([1, 1])

with col_heat:
    st.subheader("ABC-XYZ 9-Box Matrix Cross-Tabulation")
    heatmap_metric = st.radio(
        "Display Heatmap Metric:",
        options=["SKU Count", "Total Inventory Valuation ($)"],
        horizontal=True,
    )

    summary_table = generate_abc_xyz_summary(filtered_df if len(filtered_df) > 0 else df)

    if heatmap_metric == "SKU Count":
        pivot_data = summary_table.pivot(index="abc_class", columns="xyz_class", values="count").reindex(
            index=["A", "B", "C"], columns=["X", "Y", "Z"]
        ).fillna(0)
        z_vals = pivot_data.values
        text_template = "%{z}"
        hover_template = "ABC: %{y}<br>XYZ: %{x}<br>SKUs: %{z}<extra></extra>"
        color_scale = "Blues"
    else:
        pivot_data = summary_table.pivot(index="abc_class", columns="xyz_class", values="total_stock_value").reindex(
            index=["A", "B", "C"], columns=["X", "Y", "Z"]
        ).fillna(0.0)
        z_vals = pivot_data.values
        text_template = "$%{z:,.0f}"
        hover_template = "ABC: %{y}<br>XYZ: %{x}<br>Valuation: $%{z:,.2f}<extra></extra>"
        color_scale = "Teal"

    fig_heat = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            x=["X (Stable)", "Y (Variable)", "Z (Erratic)"],
            y=["A (High Value)", "B (Medium Value)", "C (Low Value)"],
            colorscale=color_scale,
            texttemplate=text_template,
            textfont={"size": 13},
            hovertemplate=hover_template,
        )
    )
    fig_heat.update_layout(
        template="plotly_white",
        height=360,
        margin=dict(t=20, b=20, l=40, r=20),
        xaxis_title="Demand Predictability (XYZ)",
        yaxis_title="Monetary Value (ABC Pareto)",
    )
    st.plotly_chart(fig_heat, use_container_width=True)

with col_donut:
    st.subheader("Inventory Health Distribution")
    status_counts = filtered_df["stock_status"].value_counts().reset_index()
    status_counts.columns = ["Stock Status", "SKU Count"]

    color_map = {
        "HEALTHY": "#10B981",
        "REORDER_NOW": "#F59E0B",
        "REORDER NOW": "#F59E0B",
        "BELOW_SAFETY_STOCK": "#FB7185",
        "CRITICAL_STOCKOUT": "#EF4444",
        "CRITICAL STOCKOUT": "#EF4444",
        "OVERSTOCKED": "#6366F1",
    }

    fig_donut = px.pie(
        status_counts,
        names="Stock Status",
        values="SKU Count",
        color="Stock Status",
        color_discrete_map=color_map,
        hole=0.48,
    )
    fig_donut.update_traces(textinfo="percent+label", textposition="inside")
    fig_donut.update_layout(
        template="plotly_white",
        height=360,
        margin=dict(t=20, b=20, l=20, r=20),
        showlegend=False,
    )
    st.plotly_chart(fig_donut, use_container_width=True)

st.divider()

# -------------------------------------------------------------
# Row 2: "Action Required" Register with Badge Styling
# -------------------------------------------------------------
st.subheader("🚨 Priority Action Required Register")
st.markdown("Items requiring immediate intervention due to stockouts or crossing statistical Reorder Points (ROP).")

action_filter = st.selectbox(
    "Filter Action Queue",
    options=["CRITICAL_STOCKOUT & REORDER_NOW", "CRITICAL_STOCKOUT Only", "REORDER_NOW Only", "All Filtered Items"],
)

if action_filter == "CRITICAL_STOCKOUT Only":
    action_items = filtered_df[filtered_df["stock_status"].isin(["CRITICAL_STOCKOUT", "CRITICAL STOCKOUT"])]
elif action_filter == "REORDER_NOW Only":
    action_items = filtered_df[filtered_df["stock_status"].isin(["REORDER_NOW", "REORDER NOW"])]
elif action_filter == "CRITICAL_STOCKOUT & REORDER_NOW":
    action_items = filtered_df[
        filtered_df["stock_status"].isin(["CRITICAL_STOCKOUT", "CRITICAL STOCKOUT", "BELOW_SAFETY_STOCK", "REORDER_NOW", "REORDER NOW"])
    ]
else:
    action_items = filtered_df

display_cols = [
    "sku_id",
    "category",
    "unit_cost",
    "current_stock",
    "safety_stock",
    "reorder_point",
    "eoq",
    "recommended_order_qty",
    "recommended_order_cost",
    "stock_status",
    "abc_xyz",
]

# Configure table with badges for stock status
st.dataframe(
    action_items[display_cols].sort_values(by=["current_stock", "recommended_order_cost"], ascending=[True, False]),
    use_container_width=True,
    hide_index=True,
    column_config={
        "unit_cost": st.column_config.NumberColumn(format="$%.2f"),
        "recommended_order_cost": st.column_config.NumberColumn(format="$%.2f"),
        "stock_status": st.column_config.TextColumn(
            label="Stock Status",
            help="Operational replenishment priority",
        ),
        "abc_xyz": st.column_config.TextColumn(label="Segment"),
    },
)

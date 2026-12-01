"""
Unit and Integration Test Suite for Inventory Optimization System.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.data_loader import InventoryDataLoader, InventoryItemSchema
from src.eoq import calculate_eoq, calculate_eoq_cost_breakdown, compute_eoq_portfolio
from src.inventory_analysis import (
    calculate_abc_classification,
    calculate_xyz_classification,
    compute_abc_xyz_matrix,
    perform_abc_analysis,
)
from src.optimization import optimize_inventory_budget
from src.reorder_engine import ReorderRecommendationEngine, StockStatus
from src.safety_stock import calculate_reorder_point, calculate_safety_stock, get_z_factor
from src.simulation import (
    compare_policies,
    simulate_inventory_policy,
    simulate_inventory_trajectory,
)


@pytest.fixture
def sample_csv_path():
    path = Path(__file__).resolve().parent.parent / "data" / "sample_inventory_data.csv"
    assert path.exists(), f"Benchmark data file not found at {path}"
    return path


@pytest.fixture
def sample_dataframe(sample_csv_path):
    loader = InventoryDataLoader(sample_csv_path)
    return loader.load_data()


# ---------------------------------------------------------
# Test Data Loader & Validation
# ---------------------------------------------------------

def test_data_loader_success(sample_dataframe):
    df = sample_dataframe
    assert len(df) == 60
    assert set(InventoryItemSchema.REQUIRED_COLUMNS).issubset(set(df.columns))
    assert "annual_demand" in df.columns
    assert "annual_holding_cost_per_unit" in df.columns
    assert "current_inventory_value" in df.columns
    assert (df["unit_cost"] >= 5.0).all() and (df["unit_cost"] <= 450.0).all()
    assert (df["holding_cost_rate"] >= 0.15).all() and (df["holding_cost_rate"] <= 0.25).all()


def test_data_loader_missing_columns():
    invalid_df = pd.DataFrame({"sku_id": ["SKU-1"]})
    loader = InventoryDataLoader()
    with pytest.raises(ValueError, match="Missing required columns"):
        loader.load_data(invalid_df)


def test_data_loader_negative_stock():
    invalid_df = pd.DataFrame({
        "sku_id": ["SKU-1"],
        "sku_name": ["Part"],
        "category": ["Electronics"],
        "unit_cost": [10.0],
        "holding_cost_rate": [0.2],
        "ordering_cost": [50.0],
        "avg_daily_demand": [10.0],
        "demand_std_dev": [2.0],
        "avg_lead_time_days": [5.0],
        "lead_time_std_dev": [1.0],
        "current_stock": [-10],
        "current_reorder_qty": [100],
    })
    loader = InventoryDataLoader()
    with pytest.raises(ValueError, match="current_stock cannot be negative"):
        loader.load_data(invalid_df)


# ---------------------------------------------------------
# Test EOQ Calculations
# ---------------------------------------------------------

def test_calculate_eoq_exact():
    # D = 10,000, S = $50, H = $4/unit/yr -> EOQ = sqrt(2 * 10000 * 50 / 4) = sqrt(250,000) = 500
    eoq = calculate_eoq(annual_demand=10000, ordering_cost=50, holding_cost_per_unit=4)
    assert eoq == 500


def test_calculate_eoq_textbook_known_values():
    """Verify EOQ textbook values: D=1000, S=10, H=2 -> EOQ = sqrt(2*1000*10/2) = 100."""
    res = calculate_eoq(annual_demand=1000, ordering_cost=10, holding_cost_per_unit=2)
    assert res["eoq"] == 100
    assert res == 100
    assert res["optimal_orders_per_year"] == 10.0
    assert res["annual_ordering_cost"] == 100.0
    assert res["annual_holding_cost"] == 100.0
    assert res["total_annual_cost"] == 200.0


def test_calculate_eoq_edge_cases():
    """Verify edge cases: zero demand, zero holding cost, negative parameters."""
    # Zero demand
    res_zero_d = calculate_eoq(annual_demand=0, ordering_cost=50, holding_cost_per_unit=4)
    assert res_zero_d["eoq"] == 0
    assert res_zero_d["total_annual_cost"] == 0.0

    # Zero holding cost
    res_zero_h = calculate_eoq(annual_demand=1000, ordering_cost=50, holding_cost_per_unit=0)
    assert res_zero_h["eoq"] == 0
    assert res_zero_h["total_annual_cost"] == 0.0

    # Negative setup cost
    res_neg_s = calculate_eoq(annual_demand=1000, ordering_cost=-20, holding_cost_per_unit=4)
    assert res_neg_s["eoq"] == 0


def test_eoq_cost_breakdown():
    # At EOQ (Q=500), ordering cost == holding cost
    costs = calculate_eoq_cost_breakdown(
        order_qty=500,
        annual_demand=10000,
        ordering_cost=50,
        holding_cost_per_unit=4,
    )
    assert costs["orders_per_year"] == 20
    assert pytest.approx(costs["annual_ordering_cost"], 0.01) == 1000.0
    assert pytest.approx(costs["annual_holding_cost"], 0.01) == 1000.0
    assert pytest.approx(costs["total_inventory_cost"], 0.01) == 2000.0
    assert costs["cycle_stock"] == 250.0


def test_compute_eoq_portfolio(sample_dataframe):
    df_eoq = compute_eoq_portfolio(sample_dataframe)
    assert "eoq" in df_eoq.columns
    assert "annual_cost_savings" in df_eoq.columns
    assert (df_eoq["eoq"] > 0).all()
    assert (df_eoq["annual_cost_savings"] >= 0).all()


# ---------------------------------------------------------
# Test Safety Stock & ROP
# ---------------------------------------------------------

def test_z_factor():
    z_95 = get_z_factor(0.95)
    z_99 = get_z_factor(0.99)
    assert pytest.approx(z_95, 0.001) == 1.645
    assert pytest.approx(z_99, 0.001) == 2.326

    with pytest.raises(ValueError):
        get_z_factor(0.40)


def test_safety_stock_methods():
    d_mean, d_std = 20.0, 4.0
    lt_mean, lt_std = 9.0, 2.0
    z = get_z_factor(0.95)

    # Demand only: z * sigma_D * sqrt(L) = 1.64485 * 4 * 3 = 19.738 -> round = 20
    ss_demand = calculate_safety_stock(d_mean, d_std, lt_mean, lt_std, 0.95, method="demand_only")
    assert ss_demand == round(z * 4.0 * np.sqrt(9.0))

    # Lead time only: z * D * sigma_L = 1.64485 * 20 * 2 = 65.79 -> round = 66
    ss_lt = calculate_safety_stock(d_mean, d_std, lt_mean, lt_std, 0.95, method="lead_time_only")
    assert ss_lt == round(z * 20.0 * 2.0)

    # Combined: King's formula
    ss_comb = calculate_safety_stock(d_mean, d_std, lt_mean, lt_std, 0.95, method="combined")
    var_comb = (lt_mean * (d_std**2)) + ((d_mean**2) * (lt_std**2))
    assert ss_comb == round(z * np.sqrt(var_comb))


def test_safety_stock_service_levels_95_and_99():
    """Verify Safety Stock at 95% and 99% service levels using scipy.stats.norm.ppf."""
    d_mean, d_std = 25.0, 5.0
    lt_mean, lt_std = 9.0, 2.0

    z_95 = float(stats.norm.ppf(0.95))
    z_99 = float(stats.norm.ppf(0.99))

    ss_95 = calculate_safety_stock(d_mean, d_std, lt_mean, lt_std, service_level=0.95)
    ss_99 = calculate_safety_stock(d_mean, d_std, lt_mean, lt_std, service_level=0.99)

    var = (lt_mean * (d_std**2)) + ((d_mean**2) * (lt_std**2))
    assert ss_95 == round(z_95 * np.sqrt(var))
    assert ss_99 == round(z_99 * np.sqrt(var))
    assert ss_99 > ss_95


def test_reorder_point():
    # ROP = D * L + SS = (20 * 9) + 69 = 180 + 69 = 249
    rop = calculate_reorder_point(avg_daily_demand=20, avg_lead_time_days=9, safety_stock=69)
    assert rop == 249


# ---------------------------------------------------------
# Test Inventory Analysis (ABC / XYZ)
# ---------------------------------------------------------

def test_abc_classification(sample_dataframe):
    abc_df = calculate_abc_classification(sample_dataframe)
    assert "abc_class" in abc_df.columns
    classes = set(abc_df["abc_class"].unique())
    assert classes.issubset({"A", "B", "C"})
    assert (abc_df["abc_class"] == "A").sum() > 0


def test_abc_classification_boundary_percentages_sum_100():
    """Verify ABC classification cumulative percentages sum to 100% and align with boundaries."""
    df = pd.DataFrame({
        "sku_id": [f"SKU-{i}" for i in range(1, 6)],
        "annual_consumption_value": [500.0, 200.0, 150.0, 100.0, 50.0],  # Total = 1000
    })
    res = perform_abc_analysis(df)

    # Final item cumulative percentage must equal 100.0%
    assert pytest.approx(res["cumulative_percentage"].iloc[-1], 0.01) == 100.0

    # Check boundary classification
    # SKU-1: 500 (50%) -> A (<= 70%)
    # SKU-2: 700 (70%) -> A (<= 70%)
    # SKU-3: 850 (85%) -> B (70% - 90%)
    # SKU-4: 950 (95%) -> C (> 90%)
    # SKU-5: 1000 (100%) -> C (> 90%)
    assert list(res["abc_class"]) == ["A", "A", "B", "C", "C"]


def test_xyz_classification(sample_dataframe):
    xyz_df = calculate_xyz_classification(sample_dataframe)
    assert "xyz_class" in xyz_df.columns
    classes = set(xyz_df["xyz_class"].unique())
    assert classes.issubset({"X", "Y", "Z"})


def test_compute_abc_xyz_matrix(sample_dataframe):
    analyzed_df, crosstab = compute_abc_xyz_matrix(sample_dataframe)
    assert "abc_xyz" in analyzed_df.columns
    assert "replenishment_strategy" in analyzed_df.columns
    assert crosstab.values.sum() == len(sample_dataframe)


# ---------------------------------------------------------
# Test Reorder Recommendation Engine
# ---------------------------------------------------------

def test_reorder_recommendation_engine(sample_dataframe):
    engine = ReorderRecommendationEngine(service_level=0.95)
    result_df = engine.evaluate_portfolio(sample_dataframe)
    kpis = engine.generate_executive_kpis(result_df)

    assert "stock_status" in result_df.columns
    assert "recommended_order_qty" in result_df.columns
    assert "action_required" in result_df.columns
    assert kpis["total_items"] == 60
    assert kpis["critical_stockouts"] + kpis["reorder_needed"] + kpis["healthy_items"] + kpis["overstocked_items"] == 60


# ---------------------------------------------------------
# Test Constrained Optimization
# ---------------------------------------------------------

def test_optimize_inventory_budget(sample_dataframe):
    # Unconstrained
    uncon = optimize_inventory_budget(sample_dataframe, max_budget=None)
    assert (uncon["is_constrained"] == False).all()

    # Highly restrictive budget
    tight_budget = 50000.0
    con = optimize_inventory_budget(sample_dataframe, max_budget=tight_budget)
    assert (con["is_constrained"] == True).all()
    assert con["budget_utilization"].iloc[0] <= tight_budget * 1.05


# ---------------------------------------------------------
# Test Monte Carlo Simulation
# ---------------------------------------------------------

def test_simulate_inventory_trajectory():
    traj_df, metrics = simulate_inventory_trajectory(
        avg_daily_demand=20.0,
        demand_std_dev=3.0,
        avg_lead_time_days=7.0,
        lead_time_std_dev=1.0,
        order_quantity=200,
        reorder_point=160,
        initial_stock=200,
        unit_cost=50.0,
        holding_cost_rate=0.20,
        ordering_cost=60.0,
        days=90,
        seed=42,
    )

    assert len(traj_df) == 90
    assert 0.0 <= metrics.fill_rate_pct <= 100.0
    assert 0.0 <= metrics.cycle_service_level_pct <= 100.0
    assert metrics.total_cost > 0


def test_simulation_policy_output_shapes_and_sanity():
    """Verify simulate_inventory_policy daily output shape and metric sanity."""
    days = 120
    df = simulate_inventory_policy(
        avg_daily_demand=25.0,
        demand_std_dev=4.0,
        avg_lead_time=8.0,
        lead_time_std_dev=2.0,
        initial_stock=150,
        order_qty=200,
        reorder_point=160,
        unit_cost=30.0,
        holding_cost_rate=0.20,
        ordering_cost=40.0,
        days=days,
        seed=42,
    )

    # 1. Output shape check
    assert len(df) == days
    required_cols = [
        "inventory_level",
        "unmet_demand_lost_sales",
        "daily_holding_cost",
        "daily_ordering_cost",
    ]
    for col in required_cols:
        assert col in df.columns

    # 2. Metric sanity checks
    assert (df["inventory_level"] >= 0).all()
    assert (df["unmet_demand_lost_sales"] >= 0).all()
    assert (df["daily_holding_cost"] >= 0).all()
    assert (df["daily_ordering_cost"] >= 0).all()


def test_compare_policies():
    """Verify compare_policies runs Policy A vs Policy B and outputs expected summary KPIs."""
    params = {
        "avg_daily_demand": 20.0,
        "demand_std_dev": 3.0,
        "avg_lead_time": 7.0,
        "lead_time_std_dev": 1.0,
        "unit_cost": 50.0,
        "holding_cost_rate": 0.20,
        "ordering_cost": 60.0,
        "current_reorder_qty": 300,
        "naive_reorder_point": 140,
        "days": 90,
        "seed": 42,
    }
    comparison = compare_policies(params)

    assert len(comparison) == 2
    assert "Policy A (Legacy)" in comparison.index
    assert "Policy B (Optimal)" in comparison.index

    for col in [
        "total_stockout_days",
        "total_lost_sales_units",
        "service_level_realized_pct",
        "cumulative_total_cost",
    ]:
        assert col in comparison.columns
        assert (comparison[col] >= 0).all()

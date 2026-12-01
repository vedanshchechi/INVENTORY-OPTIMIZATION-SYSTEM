"""
Unit tests for mathematical optimization algorithms:
- src.eoq: calculate_eoq, compute_batch_eoq
- src.safety_stock: calculate_safety_stock
- src.reorder_engine: calculate_reorder_point, evaluate_inventory_health
- src.optimization: evaluate_cost_optimization
"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.data_loader import load_inventory_data
from src.eoq import calculate_eoq, compute_batch_eoq
from src.optimization import evaluate_cost_optimization
from src.reorder_engine import calculate_reorder_point, evaluate_inventory_health
from src.safety_stock import calculate_safety_stock


# =====================================================================
# 1. Tests for src/eoq.py
# =====================================================================

def test_calculate_eoq_scalar_breakdown():
    """Test exact EOQ and cost decomposition for scalar inputs."""
    # D = 10,000, S = 50, H = 4 -> EOQ = sqrt(2 * 10000 * 50 / 4) = 500
    res = calculate_eoq(annual_demand=10000, ordering_cost=50, holding_cost_per_unit=4)

    assert isinstance(res, dict)
    assert res["eoq"] == 500
    assert res == 500  # Supports direct numeric comparison
    assert res["optimal_orders_per_year"] == 20.0  # 10,000 / 500
    assert res["annual_ordering_cost"] == 1000.0   # 20 * 50
    assert res["annual_holding_cost"] == 1000.0    # (500 / 2) * 4
    assert res["total_annual_cost"] == 2000.0      # 1000 + 1000


def test_calculate_eoq_zero_and_invalid_inputs():
    """Verify safe handling of zero or non-positive inputs."""
    res_zero_d = calculate_eoq(annual_demand=0, ordering_cost=50, holding_cost_per_unit=4)
    assert res_zero_d["eoq"] == 0
    assert res_zero_d["total_annual_cost"] == 0.0

    res_zero_h = calculate_eoq(annual_demand=1000, ordering_cost=50, holding_cost_per_unit=0)
    assert res_zero_h["eoq"] == 0
    assert res_zero_h["total_annual_cost"] == 0.0

    res_neg_s = calculate_eoq(annual_demand=1000, ordering_cost=-10, holding_cost_per_unit=4)
    assert res_neg_s["eoq"] == 0


def test_compute_batch_eoq_dataframe():
    """Verify compute_batch_eoq enriches a DataFrame with EOQ metrics."""
    df = pd.DataFrame({
        "sku_id": ["SKU1", "SKU2"],
        "annual_demand": [10000.0, 5000.0],
        "ordering_cost": [50.0, 40.0],
        "annual_holding_cost_per_unit": [4.0, 1.0],
        "current_reorder_qty": [250, 1000],
    })
    res_df = compute_batch_eoq(df)

    assert "eoq" in res_df.columns
    assert "optimal_orders_per_year" in res_df.columns
    assert "annual_ordering_cost" in res_df.columns
    assert "annual_holding_cost" in res_df.columns
    assert "total_annual_cost" in res_df.columns
    assert "annual_cost_savings" in res_df.columns

    # SKU1: EOQ = 500, SKU2: EOQ = sqrt(2 * 5000 * 40 / 1) = sqrt(400000) = 632
    assert res_df.loc[0, "eoq"] == 500
    assert res_df.loc[1, "eoq"] == 632


# =====================================================================
# 2. Tests for src/safety_stock.py
# =====================================================================

def test_calculate_safety_stock_combined_and_constant():
    """Verify safety stock using scipy.stats.norm.ppf with combined vs constant lead time."""
    avg_d, std_d = 20.0, 4.0
    avg_lt, std_lt = 9.0, 2.0
    z_95 = float(stats.norm.ppf(0.95))

    # Constant lead time (std_lead_time is None or 0)
    # Formula: Z * std_d * sqrt(avg_lt) = z_95 * 4 * 3 = 19.738 -> round 20
    ss_const_none = calculate_safety_stock(avg_d, std_d, avg_lt, std_lead_time=None, service_level=0.95)
    ss_const_zero = calculate_safety_stock(avg_d, std_d, avg_lt, std_lead_time=0.0, service_level=0.95)
    expected_const = round(z_95 * std_d * np.sqrt(avg_lt))
    assert ss_const_none == expected_const
    assert ss_const_zero == expected_const

    # Combined demand and lead-time variability:
    # Var = (9 * 16) + (400 * 4) = 144 + 1600 = 1744 -> sqrt = 41.761
    # SS = z_95 * 41.761 = 1.64485 * 41.761 = 68.69 -> round 69
    ss_combined = calculate_safety_stock(avg_d, std_d, avg_lt, std_lt, service_level=0.95)
    expected_comb = round(z_95 * np.sqrt((avg_lt * (std_d**2)) + ((avg_d**2) * (std_lt**2))))
    assert ss_combined == expected_comb


# =====================================================================
# 3. Tests for src/reorder_engine.py
# =====================================================================

def test_calculate_reorder_point():
    """Test ROP formula: ROP = (avg_daily_demand * avg_lead_time) + safety_stock."""
    rop = calculate_reorder_point(avg_daily_demand=25.0, avg_lead_time=8.0, safety_stock=50)
    assert rop == (25.0 * 8.0) + 50  # 200 + 50 = 250


def test_evaluate_inventory_health_categories():
    """
    Test categorization:
    - CRITICAL_STOCKOUT: current_stock <= 0
    - BELOW_SAFETY_STOCK: 0 < current_stock < safety_stock
    - REORDER_NOW: safety_stock <= current_stock <= reorder_point
    - HEALTHY: reorder_point < current_stock <= (reorder_point + safety_stock * 2)
    - OVERSTOCKED: current_stock > (reorder_point + safety_stock * 2)
    """
    rop = 100.0
    ss = 30.0

    # 1. Critical Stockout (<= 0)
    assert evaluate_inventory_health(0, rop, ss) == "CRITICAL_STOCKOUT"
    assert evaluate_inventory_health(-10, rop, ss) == "CRITICAL_STOCKOUT"

    # 2. Below Safety Stock (0 < stock < 30)
    assert evaluate_inventory_health(15, rop, ss) == "BELOW_SAFETY_STOCK"
    assert evaluate_inventory_health(29, rop, ss) == "BELOW_SAFETY_STOCK"

    # 3. Reorder Now (30 <= stock <= 100)
    assert evaluate_inventory_health(30, rop, ss) == "REORDER_NOW"
    assert evaluate_inventory_health(75, rop, ss) == "REORDER_NOW"
    assert evaluate_inventory_health(100, rop, ss) == "REORDER_NOW"

    # 4. Healthy (100 < stock <= 100 + 2*30 = 160)
    assert evaluate_inventory_health(101, rop, ss) == "HEALTHY"
    assert evaluate_inventory_health(140, rop, ss) == "HEALTHY"
    assert evaluate_inventory_health(160, rop, ss) == "HEALTHY"

    # 5. Overstocked (> 160)
    assert evaluate_inventory_health(161, rop, ss) == "OVERSTOCKED"
    assert evaluate_inventory_health(300, rop, ss) == "OVERSTOCKED"


# =====================================================================
# 4. Tests for src/optimization.py
# =====================================================================

def test_evaluate_cost_optimization():
    """Test cost optimization comparing baseline current_reorder_qty with optimal EOQ."""
    df = pd.DataFrame({
        "sku_id": ["SKU101"],
        "unit_cost": [100.0],
        "holding_cost_rate": [0.20],  # H = 20.0
        "ordering_cost": [50.0],      # S = 50.0
        "annual_demand": [10000.0],   # D = 10000.0
        "current_reorder_qty": [1000],# Baseline Q = 1000
    })
    # Optimal EOQ = sqrt(2 * 10000 * 50 / 20) = sqrt(50000) = 224
    res = evaluate_cost_optimization(df)

    row = res.iloc[0]
    assert row["eoq"] == 224

    # Baseline cost: Q=1000 -> (10000/1000)*50 + (1000/2)*20 = 500 + 10000 = 10500
    assert row["baseline_total_cost"] == 10500.0
    # Baseline working capital: (1000 / 2) * 100 = 50000
    assert row["baseline_cycle_working_capital"] == 50000.0

    # Optimized cost: Q=224 -> (10000/224)*50 + (224/2)*20 = 2232.14 + 2240 = 4472.14
    assert pytest.approx(row["optimized_total_cost"], 0.1) == 4472.14
    # Optimized working capital: (224 / 2) * 100 = 11200
    assert row["optimized_cycle_working_capital"] == 11200.0

    # Savings & reductions
    expected_savings = 10500.0 - 4472.14
    assert pytest.approx(row["annual_cost_savings"], 0.1) == expected_savings
    assert row["cost_savings_pct"] > 50.0  # More than 50% savings

    expected_capital_reduction = 50000.0 - 11200.0
    assert pytest.approx(row["working_capital_reduction"], 0.1) == expected_capital_reduction
    assert pytest.approx(row["working_capital_reduction_pct"], 0.1) == (38800.0 / 50000.0) * 100.0

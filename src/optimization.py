"""
Multi-Item Inventory Optimization Engine.

Solves constrained lot-sizing under working capital (budget) constraints,
and evaluates cost optimization and working capital reduction between
legacy ordering and Wilson EOQ.
"""

from typing import Dict, Optional
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.eoq import calculate_eoq


def evaluate_cost_optimization(df: pd.DataFrame) -> pd.DataFrame:
    """
    Evaluate cost optimization and working capital benefits of EOQ lot-sizing vs baseline.

    Computes:
    - Baseline annual cost using 'current_reorder_qty' (ordering + holding)
    - Optimized annual cost using 'eoq'
    - 'annual_cost_savings' ($): max(0, baseline_total_cost - optimized_total_cost)
    - 'cost_savings_pct' (%): percentage reduction in total carrying and ordering cost
    - 'working_capital_reduction' ($): baseline_cycle_capital - optimized_cycle_capital
    - 'working_capital_reduction_pct' (%): percentage working capital freed

    Parameters
    ----------
    df : pd.DataFrame
        Inventory DataFrame.

    Returns
    -------
    pd.DataFrame
        Enriched DataFrame with cost optimization and working capital metrics.
    """
    res = df.copy()

    # Ensure baseline parameters are present
    if "annual_demand" not in res.columns:
        res["annual_demand"] = res["avg_daily_demand"] * 365.0

    if "annual_holding_cost_per_unit" not in res.columns:
        if "unit_holding_cost" in res.columns:
            res["annual_holding_cost_per_unit"] = res["unit_holding_cost"]
        else:
            res["annual_holding_cost_per_unit"] = res["unit_cost"] * res["holding_cost_rate"]

    d = res["annual_demand"].values
    s = res["ordering_cost"].values
    h = res["annual_holding_cost_per_unit"].values
    c = res["unit_cost"].values

    # Calculate EOQ if not present
    if "eoq" not in res.columns:
        eoq_dict = calculate_eoq(d, s, h)
        res["eoq"] = np.round(eoq_dict["eoq"]).astype(int)

    q_opt = np.maximum(1.0, res["eoq"].values.astype(float))

    # Baseline lot size (legacy current_reorder_qty)
    if "current_reorder_qty" not in res.columns:
        res["current_reorder_qty"] = np.round(q_opt).astype(int)

    q_base = np.maximum(1.0, res["current_reorder_qty"].values.astype(float))

    # 1. Baseline Costs & Working Capital
    baseline_orders = d / q_base
    baseline_order_cost = baseline_orders * s
    baseline_hold_cost = (q_base / 2.0) * h
    baseline_total_cost = baseline_order_cost + baseline_hold_cost
    baseline_cycle_capital = (q_base / 2.0) * c

    res["baseline_orders_per_year"] = baseline_orders
    res["baseline_annual_ordering_cost"] = baseline_order_cost
    res["baseline_annual_holding_cost"] = baseline_hold_cost
    res["baseline_total_cost"] = baseline_total_cost
    res["legacy_total_cost"] = baseline_total_cost
    res["baseline_cycle_working_capital"] = baseline_cycle_capital

    # 2. Optimized Costs & Working Capital
    opt_orders = d / q_opt
    opt_order_cost = opt_orders * s
    opt_hold_cost = (q_opt / 2.0) * h
    opt_total_cost = opt_order_cost + opt_hold_cost
    opt_cycle_capital = (q_opt / 2.0) * c

    res["optimized_orders_per_year"] = opt_orders
    res["optimal_orders_per_year"] = opt_orders
    res["optimized_annual_ordering_cost"] = opt_order_cost
    res["eoq_annual_ordering_cost"] = opt_order_cost
    res["optimized_annual_holding_cost"] = opt_hold_cost
    res["eoq_annual_holding_cost"] = opt_hold_cost
    res["optimized_total_cost"] = opt_total_cost
    res["eoq_total_cost"] = opt_total_cost
    res["optimized_cycle_working_capital"] = opt_cycle_capital

    # 3. Savings & Capital Reductions
    annual_cost_savings = np.maximum(0.0, baseline_total_cost - opt_total_cost)
    cost_savings_pct = np.where(baseline_total_cost > 0, (annual_cost_savings / baseline_total_cost) * 100.0, 0.0)

    working_capital_reduction = baseline_cycle_capital - opt_cycle_capital
    working_capital_reduction_pct = np.where(
        baseline_cycle_capital > 0,
        (working_capital_reduction / baseline_cycle_capital) * 100.0,
        0.0,
    )

    res["annual_cost_savings"] = np.round(annual_cost_savings, 2)
    res["cost_savings_pct"] = np.round(cost_savings_pct, 2)
    res["working_capital_reduction"] = np.round(working_capital_reduction, 2)
    res["working_capital_reduction_pct"] = np.round(working_capital_reduction_pct, 2)

    return res


def optimize_inventory_budget(
    df: pd.DataFrame,
    max_budget: Optional[float] = None,
    tolerance: float = 1e-5,
) -> pd.DataFrame:
    """
    Optimize lot sizes across multi-item portfolio under working capital budget constraint.

    Objective:
        Minimize Total Cost = sum( (D_i / Q_i) * S_i + (Q_i / 2) * H_i )
    Subject to:
        sum( (Q_i / 2) * unit_cost_i ) <= max_budget (Average Cycle Inventory Capital)
        Q_i >= 1 for all i
    """
    data = df.copy()
    n_items = len(data)

    if "annual_demand" not in data.columns:
        data["annual_demand"] = data["avg_daily_demand"] * 365.0
    if "annual_holding_cost_per_unit" not in data.columns:
        data["annual_holding_cost_per_unit"] = data["unit_cost"] * data["holding_cost_rate"]

    d = data["annual_demand"].values
    s = data["ordering_cost"].values
    c = data["unit_cost"].values
    h = data["annual_holding_cost_per_unit"].values

    # Unconstrained EOQ
    unconstrained_eoq = np.sqrt((2.0 * d * s) / np.maximum(1e-9, h))
    unconstrained_cycle_capital = np.sum((unconstrained_eoq / 2.0) * c)

    if max_budget is None or unconstrained_cycle_capital <= max_budget:
        data["constrained_q"] = np.round(unconstrained_eoq).astype(int)
        data["is_constrained"] = False
        data["budget_utilization"] = unconstrained_cycle_capital
        return data

    # Budget is restrictive: Solve using SciPy SLSQP
    def objective(q: np.ndarray) -> float:
        orders_cost = np.sum((d / q) * s)
        holding_cost = np.sum((q / 2.0) * h)
        return float(orders_cost + holding_cost)

    def gradient(q: np.ndarray) -> np.ndarray:
        return -(d * s) / (q**2) + (h / 2.0)

    # Constraint: max_budget - sum( (q / 2) * c ) >= 0
    budget_constraint = {
        "type": "ineq",
        "fun": lambda q: float(max_budget - np.sum((q / 2.0) * c)),
        "jac": lambda q: -c / 2.0,
    }

    bounds = [(1.0, None) for _ in range(n_items)]
    scale_factor = max_budget / unconstrained_cycle_capital
    x0 = np.maximum(1.0, unconstrained_eoq * scale_factor)

    result = minimize(
        fun=objective,
        x0=x0,
        jac=gradient,
        method="SLSQP",
        bounds=bounds,
        constraints=[budget_constraint],
        options={"ftol": tolerance, "maxiter": 200},
    )

    opt_q = result.x if result.success else x0
    data["constrained_q"] = np.maximum(1, np.round(opt_q).astype(int))
    data["is_constrained"] = True
    data["budget_utilization"] = float(np.sum((data["constrained_q"] / 2.0) * c))

    return data

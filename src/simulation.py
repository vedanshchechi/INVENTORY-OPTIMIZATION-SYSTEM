"""
Monte Carlo Daily Inventory Trajectory Simulation Engine.

Simulates stochastic daily demand, lead times, order arrivals, and stockouts
to benchmark service levels, fill rates, and operational costs under (s, Q) policies.
Provides policy comparison between legacy heuristics and optimal EOQ/ROP.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd

from src.eoq import calculate_eoq
from src.reorder_engine import calculate_reorder_point
from src.safety_stock import calculate_safety_stock


@dataclass
class SimulationMetrics:
    """Summary of simulated operational performance metrics."""

    total_demand: float
    total_sales: float
    total_lost_sales: float
    fill_rate_pct: float
    stockout_days: int
    cycle_service_level_pct: float
    orders_placed: int
    total_holding_cost: float
    total_ordering_cost: float
    total_cost: float


def simulate_inventory_policy(
    avg_daily_demand: float,
    demand_std_dev: float,
    avg_lead_time: float,
    lead_time_std_dev: float,
    initial_stock: Union[int, float],
    order_qty: Union[int, float],
    reorder_point: Union[int, float],
    unit_cost: float,
    holding_cost_rate: float,
    ordering_cost: float,
    days: int = 180,
    seed: Optional[int] = 42,
    **kwargs: Any,
) -> pd.DataFrame:
    """
    Run discrete day-by-day inventory simulation over a specified horizon.

    Parameters
    ----------
    avg_daily_demand : float
        Mean daily demand (units/day).
    demand_std_dev : float
        Standard deviation of daily demand.
    avg_lead_time : float
        Mean supplier lead time in days.
    lead_time_std_dev : float
        Standard deviation of supplier lead time in days.
    initial_stock : int or float
        Initial on-hand inventory.
    order_qty : int or float
        Batch replenishment order quantity (Q).
    reorder_point : int or float
        Reorder point threshold (s / ROP).
    unit_cost : float
        Cost per unit ($).
    holding_cost_rate : float
        Annual holding cost rate (fraction).
    ordering_cost : float
        Fixed cost per replenishment order ($).
    days : int, default=180
        Simulation duration in days.
    seed : int, optional, default=42
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Daily time-series dataframe with daily inventory levels, lost sales,
        and cost metrics.
    """
    # Accept alias avg_lead_time_days if passed
    avg_lt = kwargs.get("avg_lead_time_days", avg_lead_time)

    if seed is not None:
        np.random.seed(seed)

    daily_holding_rate = (unit_cost * holding_cost_rate) / 365.0

    on_hand = float(initial_stock)
    pipeline_orders: List[Dict[str, Any]] = []

    history: List[Dict[str, Any]] = []

    for current_day in range(1, days + 1):
        # 1. Receive incoming shipments scheduled for today
        arrivals = [order for order in pipeline_orders if order["arrival_day"] == current_day]
        for arr in arrivals:
            on_hand += arr["qty"]
        pipeline_orders = [order for order in pipeline_orders if order["arrival_day"] > current_day]

        # 2. Generate stochastic daily demand: max(0, normal(mean, std))
        demand = max(0.0, float(np.random.normal(avg_daily_demand, demand_std_dev)))

        # 3. Fulfill demand (lost sales model)
        if on_hand >= demand:
            sales = demand
            lost_sales = 0.0
            on_hand -= demand
        else:
            sales = on_hand
            lost_sales = demand - on_hand
            on_hand = 0.0

        # 4. Inventory position check: on_hand + on_order
        in_pipeline = sum(order["qty"] for order in pipeline_orders)
        inventory_position = on_hand + in_pipeline

        # 5. Place replenishment order if inventory position <= ROP
        ordered_today = False
        daily_ordering_cost = 0.0
        if inventory_position <= reorder_point:
            # Stochastic lead time: max(1, round(normal(mean, std)))
            lead_time = max(1, int(round(np.random.normal(avg_lt, lead_time_std_dev))))
            pipeline_orders.append({
                "arrival_day": current_day + lead_time,
                "qty": float(order_qty),
            })
            daily_ordering_cost = float(ordering_cost)
            ordered_today = True

        daily_holding_cost = on_hand * daily_holding_rate
        daily_total_cost = daily_holding_cost + daily_ordering_cost

        history.append({
            "day": current_day,
            "inventory_level": on_hand,
            "on_hand": on_hand,
            "on_order": in_pipeline,
            "in_pipeline": in_pipeline,
            "inventory_position": inventory_position,
            "demand": demand,
            "sales": sales,
            "unmet_demand_lost_sales": lost_sales,
            "lost_sales": lost_sales,
            "ordered_today": int(ordered_today),
            "daily_holding_cost": daily_holding_cost,
            "daily_ordering_cost": daily_ordering_cost,
            "daily_total_cost": daily_total_cost,
        })

    return pd.DataFrame(history)


def compare_policies(simulation_params: Dict[str, Any]) -> pd.DataFrame:
    """
    Simulate and benchmark Policy A (Legacy) vs. Policy B (Optimal EOQ & ROP).

    Parameters
    ----------
    simulation_params : dict
        Parameters dictionary containing:
        - 'avg_daily_demand'
        - 'demand_std_dev'
        - 'avg_lead_time' (or 'avg_lead_time_days')
        - 'lead_time_std_dev'
        - 'unit_cost'
        - 'holding_cost_rate'
        - 'ordering_cost'
        - Optional: 'current_reorder_qty', 'legacy_reorder_point', 'days', 'seed', 'service_level'

    Returns
    -------
    pd.DataFrame
        Comparative KPI summary table for Policy A and Policy B:
        - Total Stockout Days
        - Total Lost Sales Units
        - Service Level Realized (Fill Rate %)
        - Cumulative Total Cost ($)
    """
    params = simulation_params.copy()
    avg_d = float(params["avg_daily_demand"])
    std_d = float(params["demand_std_dev"])
    avg_lt = float(params.get("avg_lead_time", params.get("avg_lead_time_days", 10.0)))
    std_lt = float(params.get("lead_time_std_dev", 1.0))
    unit_cost = float(params["unit_cost"])
    holding_rate = float(params["holding_cost_rate"])
    order_cost = float(params["ordering_cost"])
    days = int(params.get("days", 180))
    seed = int(params.get("seed", 42))
    sl = float(params.get("service_level", 0.95))

    # Policy A: Legacy batch size and naive/legacy ROP
    order_qty_a = float(params.get("current_reorder_qty", params.get("legacy_order_qty", max(10, int(avg_d * 20)))))
    rop_a = float(params.get("legacy_reorder_point", params.get("naive_reorder_point", int(round(avg_d * avg_lt)))))
    init_stock_a = float(params.get("initial_stock", rop_a + order_qty_a))

    # Policy B: Optimal EOQ and statistical ROP
    annual_demand = avg_d * 365.0
    h_per_unit = unit_cost * holding_rate

    if "eoq" in params:
        order_qty_b = float(params["eoq"])
    else:
        order_qty_b = float(calculate_eoq(annual_demand, order_cost, h_per_unit)["eoq"])

    if "optimal_reorder_point" in params:
        rop_b = float(params["optimal_reorder_point"])
    else:
        ss_b = calculate_safety_stock(avg_d, std_d, avg_lt, std_lt, service_level=sl)
        rop_b = float(calculate_reorder_point(avg_d, avg_lt, ss_b))

    init_stock_b = float(params.get("initial_stock", rop_b + order_qty_b))

    # Run simulations under identical random seeds
    df_a = simulate_inventory_policy(
        avg_daily_demand=avg_d,
        demand_std_dev=std_d,
        avg_lead_time=avg_lt,
        lead_time_std_dev=std_lt,
        initial_stock=init_stock_a,
        order_qty=order_qty_a,
        reorder_point=rop_a,
        unit_cost=unit_cost,
        holding_cost_rate=holding_rate,
        ordering_cost=order_cost,
        days=days,
        seed=seed,
    )

    df_b = simulate_inventory_policy(
        avg_daily_demand=avg_d,
        demand_std_dev=std_d,
        avg_lead_time=avg_lt,
        lead_time_std_dev=std_lt,
        initial_stock=init_stock_b,
        order_qty=order_qty_b,
        reorder_point=rop_b,
        unit_cost=unit_cost,
        holding_cost_rate=holding_rate,
        ordering_cost=order_cost,
        days=days,
        seed=seed,
    )

    # Compute KPIs
    stockout_days_a = int((df_a["inventory_level"] <= 0).sum())
    lost_sales_a = float(df_a["unmet_demand_lost_sales"].sum())
    demand_a = float(df_a["demand"].sum())
    sales_a = float(df_a["sales"].sum())
    fill_rate_a = (sales_a / demand_a * 100.0) if demand_a > 0 else 100.0
    total_cost_a = float(df_a["daily_total_cost"].sum())

    stockout_days_b = int((df_b["inventory_level"] <= 0).sum())
    lost_sales_b = float(df_b["unmet_demand_lost_sales"].sum())
    demand_b = float(df_b["demand"].sum())
    sales_b = float(df_b["sales"].sum())
    fill_rate_b = (sales_b / demand_b * 100.0) if demand_b > 0 else 100.0
    total_cost_b = float(df_b["daily_total_cost"].sum())

    summary_records = [
        {
            "policy": "Policy A (Legacy)",
            "order_quantity": int(round(order_qty_a)),
            "reorder_point": int(round(rop_a)),
            "total_stockout_days": stockout_days_a,
            "total_lost_sales_units": round(lost_sales_a, 1),
            "service_level_realized_pct": round(fill_rate_a, 2),
            "cumulative_total_cost": round(total_cost_a, 2),
        },
        {
            "policy": "Policy B (Optimal)",
            "order_quantity": int(round(order_qty_b)),
            "reorder_point": int(round(rop_b)),
            "total_stockout_days": stockout_days_b,
            "total_lost_sales_units": round(lost_sales_b, 1),
            "service_level_realized_pct": round(fill_rate_b, 2),
            "cumulative_total_cost": round(total_cost_b, 2),
        },
    ]

    res_df = pd.DataFrame(summary_records)
    res_df.index = ["Policy A (Legacy)", "Policy B (Optimal)"]
    return res_df


def simulate_inventory_trajectory(
    avg_daily_demand: float,
    demand_std_dev: float,
    avg_lead_time_days: float,
    lead_time_std_dev: float,
    order_quantity: int,
    reorder_point: int,
    initial_stock: int,
    unit_cost: float,
    holding_cost_rate: float,
    ordering_cost: float,
    days: int = 180,
    seed: Optional[int] = 42,
) -> Tuple[pd.DataFrame, SimulationMetrics]:
    """
    Execute daily Monte Carlo discrete-event simulation of single-echelon inventory.
    Provides backward compatibility for existing simulation tests and pages.
    """
    traj_df = simulate_inventory_policy(
        avg_daily_demand=avg_daily_demand,
        demand_std_dev=demand_std_dev,
        avg_lead_time=avg_lead_time_days,
        lead_time_std_dev=lead_time_std_dev,
        initial_stock=initial_stock,
        order_qty=order_quantity,
        reorder_point=reorder_point,
        unit_cost=unit_cost,
        holding_cost_rate=holding_cost_rate,
        ordering_cost=ordering_cost,
        days=days,
        seed=seed,
    )

    total_demand = float(traj_df["demand"].sum())
    total_sales = float(traj_df["sales"].sum())
    total_lost = float(traj_df["unmet_demand_lost_sales"].sum())
    stockout_days = int((traj_df["inventory_level"] <= 0).sum())
    orders_placed = int(traj_df["ordered_today"].sum())
    total_holding = float(traj_df["daily_holding_cost"].sum())
    total_ordering = float(orders_placed * ordering_cost)
    total_cost = total_holding + total_ordering
    fill_rate = (total_sales / total_demand * 100.0) if total_demand > 0 else 100.0
    csl = ((days - stockout_days) / days) * 100.0

    metrics = SimulationMetrics(
        total_demand=round(total_demand, 1),
        total_sales=round(total_sales, 1),
        total_lost_sales=round(total_lost, 1),
        fill_rate_pct=round(fill_rate, 2),
        stockout_days=stockout_days,
        cycle_service_level_pct=round(csl, 2),
        orders_placed=orders_placed,
        total_holding_cost=round(total_holding, 2),
        total_ordering_cost=round(total_ordering, 2),
        total_cost=round(total_cost, 2),
    )

    return traj_df, metrics

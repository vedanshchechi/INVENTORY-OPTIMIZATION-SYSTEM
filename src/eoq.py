"""
Economic Order Quantity (EOQ) Calculation and Cost Optimization Engine.

Implements the classic Wilson lot-sizing formula and comprehensive cost trade-off
curves between fixed ordering expenses and capital holding charges.
"""

from typing import Any, Dict, Tuple, Union
import numpy as np
import pandas as pd


class EOQResult(dict):
    """
    EOQ result dictionary containing the cost breakdown and supporting
    direct numeric/equality comparisons for seamless backward compatibility.
    """

    def __init__(
        self,
        eoq: Union[int, float, np.ndarray, pd.Series],
        optimal_orders_per_year: Union[float, np.ndarray, pd.Series],
        annual_ordering_cost: Union[float, np.ndarray, pd.Series],
        annual_holding_cost: Union[float, np.ndarray, pd.Series],
        total_annual_cost: Union[float, np.ndarray, pd.Series],
    ) -> None:
        super().__init__({
            "eoq": eoq,
            "optimal_orders_per_year": optimal_orders_per_year,
            "annual_ordering_cost": annual_ordering_cost,
            "annual_holding_cost": annual_holding_cost,
            "total_annual_cost": total_annual_cost,
            # Backward-compatibility aliases
            "orders_per_year": optimal_orders_per_year,
            "total_inventory_cost": total_annual_cost,
            "cycle_stock": eoq / 2.0 if isinstance(eoq, (int, float, np.ndarray, pd.Series)) else 0.0,
        })
        self.eoq = eoq

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, (int, float, np.number)):
            return self["eoq"] == other
        return super().__eq__(other)

    def __int__(self) -> int:
        return int(self["eoq"])

    def __float__(self) -> float:
        return float(self["eoq"])


def calculate_eoq(
    annual_demand: Union[float, int, np.ndarray, pd.Series],
    ordering_cost: Union[float, int, np.ndarray, pd.Series],
    holding_cost_per_unit: Union[float, int, np.ndarray, pd.Series],
) -> EOQResult:
    """
    Compute Economic Order Quantity (Wilson formula) and comprehensive cost breakdown.

    Formula:
        EOQ = sqrt( (2 * D * S) / H )

    Calculates:
        optimal_orders_per_year = D / EOQ
        annual_ordering_cost = (D / EOQ) * S
        annual_holding_cost = (EOQ / 2) * H
        total_annual_cost = annual_ordering_cost + annual_holding_cost

    Parameters
    ----------
    annual_demand : float, array-like, or Series
        Annual consumption rate D (units/year).
    ordering_cost : float, array-like, or Series
        Fixed procurement/ordering cost S ($/order).
    holding_cost_per_unit : float, array-like, or Series
        Annual inventory holding cost per unit H ($/unit/year).

    Returns
    -------
    EOQResult (dict)
        Dictionary containing 'eoq', 'optimal_orders_per_year', 'annual_ordering_cost',
        'annual_holding_cost', and 'total_annual_cost'.
    """
    is_scalar = (
        np.isscalar(annual_demand)
        and np.isscalar(ordering_cost)
        and np.isscalar(holding_cost_per_unit)
    )

    d = np.asarray(annual_demand, dtype=float)
    s = np.asarray(ordering_cost, dtype=float)
    h = np.asarray(holding_cost_per_unit, dtype=float)

    # Safe evaluation preventing negative or zero division
    valid_mask = (d > 0) & (s > 0) & (h > 0)
    numerator = 2.0 * np.maximum(0.0, d) * np.maximum(0.0, s)
    denominator = np.where(valid_mask, h, 1e-9)

    raw_eoq = np.where(valid_mask, np.sqrt(numerator / denominator), 0.0)

    if is_scalar:
        eoq_scalar = int(round(float(raw_eoq.item()))) if valid_mask.item() else 0
        safe_eoq = max(1.0, float(eoq_scalar)) if eoq_scalar > 0 else 1.0

        if eoq_scalar > 0:
            d_val = float(d.item())
            s_val = float(s.item())
            h_val = float(h.item())
            orders = d_val / safe_eoq
            order_cost = orders * s_val
            hold_cost = (safe_eoq / 2.0) * h_val
            total_cost = order_cost + hold_cost
        else:
            orders = 0.0
            order_cost = 0.0
            hold_cost = 0.0
            total_cost = 0.0

        return EOQResult(
            eoq=eoq_scalar,
            optimal_orders_per_year=orders,
            annual_ordering_cost=order_cost,
            annual_holding_cost=hold_cost,
            total_annual_cost=total_cost,
        )

    # Array or Series
    eoq_arr = np.where(valid_mask, np.round(raw_eoq).astype(int), 0)
    safe_eoq_arr = np.maximum(1.0, eoq_arr.astype(float))

    orders_arr = np.where(valid_mask, d / safe_eoq_arr, 0.0)
    order_cost_arr = np.where(valid_mask, orders_arr * s, 0.0)
    hold_cost_arr = np.where(valid_mask, (safe_eoq_arr / 2.0) * h, 0.0)
    total_cost_arr = order_cost_arr + hold_cost_arr

    if isinstance(annual_demand, pd.Series):
        idx = annual_demand.index
        return EOQResult(
            eoq=pd.Series(eoq_arr, index=idx, name="eoq"),
            optimal_orders_per_year=pd.Series(orders_arr, index=idx, name="optimal_orders_per_year"),
            annual_ordering_cost=pd.Series(order_cost_arr, index=idx, name="annual_ordering_cost"),
            annual_holding_cost=pd.Series(hold_cost_arr, index=idx, name="annual_holding_cost"),
            total_annual_cost=pd.Series(total_cost_arr, index=idx, name="total_annual_cost"),
        )

    return EOQResult(
        eoq=eoq_arr,
        optimal_orders_per_year=orders_arr,
        annual_ordering_cost=order_cost_arr,
        annual_holding_cost=hold_cost_arr,
        total_annual_cost=total_cost_arr,
    )


def calculate_eoq_cost_breakdown(
    order_qty: Union[float, int, np.ndarray, pd.Series],
    annual_demand: Union[float, int, np.ndarray, pd.Series],
    ordering_cost: Union[float, int, np.ndarray, pd.Series],
    holding_cost_per_unit: Union[float, int, np.ndarray, pd.Series],
) -> Dict[str, Union[float, np.ndarray, pd.Series]]:
    """
    Calculate annual holding, ordering, and total relevant inventory costs for arbitrary Q.
    """
    safe_qty = np.maximum(1.0, order_qty)
    orders_per_year = annual_demand / safe_qty
    annual_ordering_cost = orders_per_year * ordering_cost
    annual_holding_cost = (safe_qty / 2.0) * holding_cost_per_unit
    total_cost = annual_ordering_cost + annual_holding_cost
    cycle_stock = safe_qty / 2.0

    return {
        "orders_per_year": orders_per_year,
        "annual_ordering_cost": annual_ordering_cost,
        "annual_holding_cost": annual_holding_cost,
        "total_inventory_cost": total_cost,
        "cycle_stock": cycle_stock,
    }


def compute_batch_eoq(df: pd.DataFrame) -> pd.DataFrame:
    """
    Vectorized DataFrame helper to compute EOQ and associated cost metrics across all items.

    Parameters
    ----------
    df : pd.DataFrame
        Inventory DataFrame containing demand, cost, and holding parameters.

    Returns
    -------
    pd.DataFrame
        Enriched DataFrame with optimal 'eoq', orders per year, and cost breakdowns.
    """
    res_df = df.copy()

    # Pre-calculate baseline metrics if missing
    if "annual_holding_cost_per_unit" not in res_df.columns:
        if "unit_holding_cost" in res_df.columns:
            res_df["annual_holding_cost_per_unit"] = res_df["unit_holding_cost"]
        else:
            res_df["annual_holding_cost_per_unit"] = res_df["unit_cost"] * res_df["holding_cost_rate"]

    if "annual_demand" not in res_df.columns:
        res_df["annual_demand"] = res_df["avg_daily_demand"] * 365.0

    # Vectorized EOQ calculation
    eoq_metrics = calculate_eoq(
        annual_demand=res_df["annual_demand"].values,
        ordering_cost=res_df["ordering_cost"].values,
        holding_cost_per_unit=res_df["annual_holding_cost_per_unit"].values,
    )

    res_df["eoq"] = np.round(eoq_metrics["eoq"]).astype(int)
    res_df["optimal_orders_per_year"] = eoq_metrics["optimal_orders_per_year"]
    res_df["eoq_orders_per_year"] = eoq_metrics["optimal_orders_per_year"]
    res_df["annual_ordering_cost"] = eoq_metrics["annual_ordering_cost"]
    res_df["eoq_annual_ordering_cost"] = eoq_metrics["annual_ordering_cost"]
    res_df["annual_holding_cost"] = eoq_metrics["annual_holding_cost"]
    res_df["eoq_annual_holding_cost"] = eoq_metrics["annual_holding_cost"]
    res_df["total_annual_cost"] = eoq_metrics["total_annual_cost"]
    res_df["eoq_total_cost"] = eoq_metrics["total_annual_cost"]

    # Compare against legacy reorder quantity if present
    if "current_reorder_qty" in res_df.columns:
        legacy_q = np.maximum(1.0, res_df["current_reorder_qty"].values)
        legacy_orders = res_df["annual_demand"].values / legacy_q
        legacy_ord_cost = legacy_orders * res_df["ordering_cost"].values
        legacy_hld_cost = (legacy_q / 2.0) * res_df["annual_holding_cost_per_unit"].values
        res_df["legacy_total_cost"] = legacy_ord_cost + legacy_hld_cost
        res_df["annual_cost_savings"] = np.maximum(0.0, res_df["legacy_total_cost"] - res_df["eoq_total_cost"])

    return res_df


# Alias for backward compatibility
compute_eoq_portfolio = compute_batch_eoq


def generate_cost_curve_data(
    annual_demand: float,
    ordering_cost: float,
    holding_cost_per_unit: float,
    optimal_q: float,
    points: int = 100,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generates cost curve data across order quantities for visualization."""
    min_q = max(1, int(optimal_q * 0.2))
    max_q = int(optimal_q * 2.5)
    q_values = np.linspace(min_q, max_q, points)

    ordering_costs = (annual_demand / q_values) * ordering_cost
    holding_costs = (q_values / 2.0) * holding_cost_per_unit
    total_costs = ordering_costs + holding_costs

    return q_values, ordering_costs, holding_costs, total_costs

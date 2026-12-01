"""
Reorder Recommendation Engine.

Evaluates current inventory positions against dynamic statistical thresholds
(ROP, EOQ, Safety Stock) to generate real-time replenishment orders and alerts.
"""

from enum import Enum
from typing import Any, Dict, Optional, Union
import numpy as np
import pandas as pd

from src.eoq import compute_batch_eoq
from src.safety_stock import compute_safety_stock_portfolio


class StockStatus(str, Enum):
    """Categorical stock status classification."""

    CRITICAL_STOCKOUT = "CRITICAL_STOCKOUT"
    BELOW_SAFETY_STOCK = "BELOW_SAFETY_STOCK"
    REORDER_NOW = "REORDER_NOW"
    HEALTHY = "HEALTHY"
    OVERSTOCKED = "OVERSTOCKED"


def calculate_reorder_point(
    avg_daily_demand: Union[float, int, np.ndarray, pd.Series],
    avg_lead_time: Union[float, int, np.ndarray, pd.Series],
    safety_stock: Union[float, int, np.ndarray, pd.Series],
    **kwargs: Any,
) -> Union[int, float, np.ndarray, pd.Series]:
    """
    Calculate Reorder Point (ROP).

    Formula:
        ROP = (avg_daily_demand * avg_lead_time) + safety_stock

    Parameters
    ----------
    avg_daily_demand : float or array-like
        Mean daily demand (units/day).
    avg_lead_time : float or array-like
        Mean supplier lead time in days.
    safety_stock : float or array-like
        Safety stock buffer threshold.

    Returns
    -------
    int, float, or array-like
        Computed reorder point.
    """
    avg_lt = kwargs.get("avg_lead_time_days", avg_lead_time)
    rop = (avg_daily_demand * avg_lt) + safety_stock

    if isinstance(rop, (np.ndarray, pd.Series)):
        return np.round(rop).astype(int)
    return round(float(rop))


def evaluate_inventory_health(
    current_stock: Union[float, int, np.ndarray, pd.Series],
    reorder_point: Union[float, int, np.ndarray, pd.Series],
    safety_stock: Union[float, int, np.ndarray, pd.Series],
) -> Union[str, np.ndarray, pd.Series]:
    """
    Categorizes stock status:
    - 'CRITICAL_STOCKOUT': current_stock <= 0
    - 'BELOW_SAFETY_STOCK': 0 < current_stock < safety_stock
    - 'REORDER_NOW': safety_stock <= current_stock <= reorder_point
    - 'HEALTHY': reorder_point < current_stock <= (reorder_point + safety_stock * 2)
    - 'OVERSTOCKED': current_stock > (reorder_point + safety_stock * 2)

    Parameters
    ----------
    current_stock : float or array-like
        On-hand stock level.
    reorder_point : float or array-like
        Replenishment trigger threshold (ROP).
    safety_stock : float or array-like
        Safety stock buffer.

    Returns
    -------
    str or array-like
        Categorical inventory health status label.
    """
    is_scalar = (
        np.isscalar(current_stock)
        and np.isscalar(reorder_point)
        and np.isscalar(safety_stock)
    )

    if is_scalar:
        c = float(current_stock)
        r = float(reorder_point)
        s = float(safety_stock)

        if c <= 0:
            return StockStatus.CRITICAL_STOCKOUT.value
        elif c < s:
            return StockStatus.BELOW_SAFETY_STOCK.value
        elif c <= r:
            return StockStatus.REORDER_NOW.value
        elif c <= (r + s * 2.0):
            return StockStatus.HEALTHY.value
        else:
            return StockStatus.OVERSTOCKED.value

    c = np.asarray(current_stock, dtype=float)
    r = np.asarray(reorder_point, dtype=float)
    s = np.asarray(safety_stock, dtype=float)

    conditions = [
        c <= 0,
        (c > 0) & (c < s),
        (c >= s) & (c <= r),
        (c > r) & (c <= (r + s * 2.0)),
        c > (r + s * 2.0),
    ]
    choices = [
        StockStatus.CRITICAL_STOCKOUT.value,
        StockStatus.BELOW_SAFETY_STOCK.value,
        StockStatus.REORDER_NOW.value,
        StockStatus.HEALTHY.value,
        StockStatus.OVERSTOCKED.value,
    ]

    res = np.select(conditions, choices, default=StockStatus.HEALTHY.value)

    if isinstance(current_stock, pd.Series):
        return pd.Series(res, index=current_stock.index, name="stock_status")
    return res


class ReorderRecommendationEngine:
    """Calculates prioritized replenishment actions across inventory portfolios."""

    def __init__(self, service_level: float = 0.95) -> None:
        self.service_level = service_level

    def evaluate_portfolio(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Runs comprehensive replenishment analysis on inventory dataframe.

        Parameters
        ----------
        df : pd.DataFrame
            Enriched inventory dataframe.

        Returns
        -------
        pd.DataFrame
            DataFrame with replenishment recommendations and status indicators.
        """
        data = df.copy()

        # Ensure EOQ and Safety Stock metrics are computed
        if "eoq" not in data.columns or "legacy_total_cost" not in data.columns:
            data = compute_batch_eoq(data)

        if "safety_stock" not in data.columns or "reorder_point" not in data.columns:
            data = compute_safety_stock_portfolio(data, service_level=self.service_level)

        # 1. Determine Stock Status via evaluate_inventory_health
        data["stock_status"] = evaluate_inventory_health(
            current_stock=data["current_stock"],
            reorder_point=data["reorder_point"],
            safety_stock=data["safety_stock"],
        )

        # 2. Recommended Order Quantity (s, Q / s, S policy)
        # If stock <= ROP, order enough to bring inventory up to (ROP + EOQ), or at least EOQ
        reorder_mask = data["current_stock"] <= data["reorder_point"]
        target_max_inventory = data["reorder_point"] + data["eoq"]
        recommended_qty = np.where(
            reorder_mask,
            np.maximum(data["eoq"], target_max_inventory - data["current_stock"]),
            0,
        )
        data["recommended_order_qty"] = np.round(recommended_qty).astype(int)

        # 3. Order Expenditure Impact
        data["recommended_order_cost"] = data["recommended_order_qty"] * data["unit_cost"]

        # 4. Excess Capital Trapped (for overstocked items)
        normal_max_level = data["reorder_point"] + data["eoq"]
        excess_units = np.maximum(0, data["current_stock"] - normal_max_level)
        data["excess_stock_units"] = excess_units
        data["excess_capital_trapped"] = excess_units * data["unit_cost"]

        # 5. Urgent Flag for Procurement Dashboard
        data["action_required"] = data["stock_status"].isin([
            StockStatus.CRITICAL_STOCKOUT.value,
            StockStatus.BELOW_SAFETY_STOCK.value,
            StockStatus.REORDER_NOW.value,
            "CRITICAL STOCKOUT",
            "REORDER NOW",
        ])

        return data

    def generate_executive_kpis(self, analyzed_df: pd.DataFrame) -> Dict[str, float]:
        """Summarizes high-level actionable metrics for executive decision making."""
        status_series = analyzed_df["stock_status"]

        crit_count = int(status_series.isin([
            StockStatus.CRITICAL_STOCKOUT.value,
            StockStatus.BELOW_SAFETY_STOCK.value,
            "CRITICAL STOCKOUT",
        ]).sum())

        reorder_count = int(status_series.isin([
            StockStatus.REORDER_NOW.value,
            "REORDER NOW",
        ]).sum())

        healthy_count = int(status_series.isin([
            StockStatus.HEALTHY.value,
        ]).sum())

        over_count = int(status_series.isin([
            StockStatus.OVERSTOCKED.value,
        ]).sum())

        return {
            "total_items": len(analyzed_df),
            "critical_stockouts": crit_count,
            "reorder_needed": reorder_count,
            "healthy_items": healthy_count,
            "overstocked_items": over_count,
            "total_immediate_purchase_cost": float(analyzed_df["recommended_order_cost"].sum()),
            "total_excess_capital": float(analyzed_df["excess_capital_trapped"].sum()),
            "potential_annual_savings": float(analyzed_df["annual_cost_savings"].sum()),
        }

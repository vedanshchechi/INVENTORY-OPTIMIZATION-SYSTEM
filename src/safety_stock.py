"""
Safety Stock and Reorder Point (ROP) Calculation Engine.

Provides exact statistical formulations for buffering demand and lead-time
variability using Gaussian inverse CDF (norm.ppf).
"""

from typing import Any, Dict, Literal, Optional, Tuple, Union
import numpy as np
import pandas as pd
from scipy import stats


def get_z_factor(service_level: float) -> float:
    """
    Compute standard normal inverse cumulative distribution function (z-score).

    Parameters
    ----------
    service_level : float
        Target non-stockout probability during lead time (e.g., 0.95 for 95%).

    Returns
    -------
    float
        Corresponding z-value from scipy.stats.norm.ppf.
    """
    if not (0.50 <= service_level < 1.0):
        raise ValueError("service_level must be in the range [0.50, 1.00)")
    return float(stats.norm.ppf(service_level))


def calculate_safety_stock(
    avg_demand: Optional[Union[float, int, np.ndarray, pd.Series]] = None,
    std_demand: Optional[Union[float, int, np.ndarray, pd.Series]] = None,
    avg_lead_time: Optional[Union[float, int, np.ndarray, pd.Series]] = None,
    std_lead_time: Optional[Union[float, int, np.ndarray, pd.Series]] = None,
    service_level: float = 0.95,
    method: Literal["combined", "demand_only", "lead_time_only"] = "combined",
    **kwargs: Any,
) -> Union[int, float, np.ndarray, pd.Series]:
    """
    Calculate safety stock combining demand and lead-time variability.

    Uses scipy.stats.norm.ppf(service_level) to derive Z-score:
        SS = Z * sqrt( (avg_lead_time * std_demand^2) + (avg_demand^2 * std_lead_time^2) )

    If std_lead_time is zero or None, falls back to constant lead time:
        SS = Z * std_demand * sqrt(avg_lead_time)

    Parameters
    ----------
    avg_demand : float or array-like
        Mean daily demand (units/day).
    std_demand : float or array-like
        Standard deviation of daily demand.
    avg_lead_time : float or array-like
        Mean supplier lead time in days.
    std_lead_time : float or array-like, optional
        Standard deviation of supplier lead time in days. If 0 or None, constant lead time is assumed.
    service_level : float, default=0.95
        Cycle service level target.
    method : str, default='combined'
        Variance component formulation ('combined', 'demand_only', 'lead_time_only').

    Returns
    -------
    int, float, or array-like
        Calculated safety stock units.
    """
    # Resolve parameter aliases
    avg_d = kwargs.get("avg_daily_demand", avg_demand)
    std_d = kwargs.get("demand_std_dev", std_demand)
    avg_lt = kwargs.get("avg_lead_time_days", avg_lead_time)
    std_lt = kwargs.get("lead_time_std_dev", std_lead_time)

    if avg_d is None or std_d is None or avg_lt is None:
        raise ValueError("Missing required arguments for safety stock calculation.")

    z = get_z_factor(service_level)

    # Convert to numpy arrays or floats
    is_scalar = (
        np.isscalar(avg_d)
        and np.isscalar(std_d)
        and np.isscalar(avg_lt)
        and (std_lt is None or np.isscalar(std_lt))
    )

    avg_d_val = np.asarray(avg_d, dtype=float)
    std_d_val = np.asarray(std_d, dtype=float)
    avg_lt_val = np.asarray(avg_lt, dtype=float)
    std_lt_val = np.asarray(std_lt, dtype=float) if std_lt is not None else None

    # Determine variance
    if method == "demand_only" or std_lt_val is None or (is_scalar and float(std_lt_val) == 0):
        variance = avg_lt_val * (std_d_val**2)
    elif method == "lead_time_only":
        variance = (avg_d_val**2) * (std_lt_val**2)
    elif method == "combined":
        if is_scalar and (std_lt is None or float(std_lt) == 0):
            variance = avg_lt_val * (std_d_val**2)
        elif not is_scalar and std_lt_val is not None:
            variance = (avg_lt_val * (std_d_val**2)) + ((avg_d_val**2) * (std_lt_val**2))
        elif is_scalar and std_lt_val is not None:
            variance = (avg_lt_val * (std_d_val**2)) + ((avg_d_val**2) * (std_lt_val**2))
        else:
            variance = avg_lt_val * (std_d_val**2)
    else:
        raise ValueError(f"Unknown safety stock method: {method}")

    ss = z * np.sqrt(np.maximum(0.0, variance))

    if isinstance(avg_d, pd.Series):
        return pd.Series(np.round(ss).astype(int), index=avg_d.index, name="safety_stock")
    elif isinstance(ss, np.ndarray) and not is_scalar:
        return np.round(ss).astype(int)

    return round(float(ss))


def calculate_reorder_point(
    avg_daily_demand: Union[float, int, np.ndarray, pd.Series] = None,
    avg_lead_time_days: Union[float, int, np.ndarray, pd.Series] = None,
    safety_stock: Union[float, int, np.ndarray, pd.Series] = None,
    **kwargs: Any,
) -> Union[int, float, np.ndarray, pd.Series]:
    """
    Calculate Reorder Point (ROP).

    Formula:
        ROP = (avg_daily_demand * avg_lead_time) + safety_stock
    """
    avg_d = kwargs.get("avg_daily_demand", avg_daily_demand)
    avg_lt = kwargs.get("avg_lead_time", kwargs.get("avg_lead_time_days", avg_lead_time_days))
    ss = kwargs.get("safety_stock", safety_stock)

    if avg_d is None or avg_lt is None or ss is None:
        raise ValueError("Missing arguments for calculate_reorder_point.")

    expected_lead_demand = avg_d * avg_lt
    rop = expected_lead_demand + ss

    if isinstance(rop, (np.ndarray, pd.Series)):
        return np.round(rop).astype(int)
    return round(float(rop))


def compute_safety_stock_portfolio(
    df: pd.DataFrame,
    service_level: float = 0.95,
    method: Literal["combined", "demand_only", "lead_time_only"] = "combined",
) -> pd.DataFrame:
    """
    Vectorized computation of safety stock and reorder points across dataframe.
    """
    df = df.copy()

    df["safety_stock"] = calculate_safety_stock(
        avg_daily_demand=df["avg_daily_demand"],
        demand_std_dev=df["demand_std_dev"],
        avg_lead_time_days=df["avg_lead_time_days"],
        lead_time_std_dev=df.get("lead_time_std_dev", None),
        service_level=service_level,
        method=method,
    )

    df["reorder_point"] = calculate_reorder_point(
        avg_daily_demand=df["avg_daily_demand"],
        avg_lead_time_days=df["avg_lead_time_days"],
        safety_stock=df["safety_stock"],
    )

    # Safety stock monetary valuation
    df["safety_stock_value"] = df["safety_stock"] * df["unit_cost"]
    df["safety_stock_holding_cost"] = df["safety_stock"] * (df["unit_cost"] * df["holding_cost_rate"])

    return df


def generate_service_level_sensitivity(
    avg_daily_demand: float,
    demand_std_dev: float,
    avg_lead_time_days: float,
    lead_time_std_dev: float,
    unit_cost: float,
    holding_cost_rate: float,
    levels: Tuple[float, ...] = (0.80, 0.85, 0.90, 0.95, 0.98, 0.99, 0.995),
) -> pd.DataFrame:
    """Evaluates non-linear safety stock and capital holding escalation across service levels."""
    results = []
    holding_cost_per_unit = unit_cost * holding_cost_rate

    for sl in levels:
        z = get_z_factor(sl)
        ss = calculate_safety_stock(
            avg_daily_demand=avg_daily_demand,
            demand_std_dev=demand_std_dev,
            avg_lead_time_days=avg_lead_time_days,
            lead_time_std_dev=lead_time_std_dev,
            service_level=sl,
            method="combined",
        )
        rop = calculate_reorder_point(avg_daily_demand, avg_lead_time_days, ss)
        ss_val = ss * unit_cost
        ss_holding = ss * holding_cost_per_unit

        results.append({
            "service_level": sl,
            "service_level_pct": f"{sl * 100:.1f}%",
            "z_score": round(z, 3),
            "safety_stock_units": ss,
            "reorder_point_units": rop,
            "safety_stock_value": round(ss_val, 2),
            "annual_holding_cost": round(ss_holding, 2),
        })

    return pd.DataFrame(results)

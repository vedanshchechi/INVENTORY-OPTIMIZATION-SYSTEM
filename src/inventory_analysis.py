"""
Inventory Analysis Engine: ABC, XYZ, and Combined Matrix Segmentation.

Implements industry-standard Pareto (ABC) and volatility (XYZ) analysis
to stratify inventory portfolios for differentiated replenishment policies.
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd

# Strategic replenishment recommendations for all 9 ABC-XYZ quadrants
STRATEGY_MAP: Dict[str, str] = {
    "AX": "Automated JIT / VMI; tight safety stocks, frequent reorders.",
    "AY": "Continuous monitoring; dynamic safety stock, forecast-driven planning.",
    "AZ": "Collaborative planning; contract-based buffers, risk-pooling, high attention.",
    "BX": "Periodic automated review; standard EOQ & safety stock policy.",
    "BY": "Periodic review with seasonal / dynamic buffers; medium safety stock.",
    "BZ": "Buffer with safety stock or make-to-order; vendor consignment.",
    "CX": "Bulk purchase / high order quantity; automated replenishment, low attention.",
    "CY": "Periodic bulk reordering; generous review intervals, minimal monitoring.",
    "CZ": "On-demand ordering / Drop-shipping; zero or minimal safety stock.",
}

# The canonical 9 quadrants
ABC_XYZ_QUADRANTS: List[Tuple[str, str]] = [
    ("A", "X"), ("A", "Y"), ("A", "Z"),
    ("B", "X"), ("B", "Y"), ("B", "Z"),
    ("C", "X"), ("C", "Y"), ("C", "Z"),
]


def perform_abc_analysis(
    df: pd.DataFrame,
    a_threshold: float = 70.0,
    b_threshold: float = 90.0,
    value_column: str = "annual_consumption_value",
) -> pd.DataFrame:
    """
    Perform ABC Pareto analysis based on cumulative annual consumption value.

    Sorts the portfolio by annual consumption value descending (breaking ties with sku_id),
    calculates the cumulative percentage of total consumption value, and classifies SKUs into:
    - 'A': Cumulative share <= 70% of total consumption value
    - 'B': 70% < Cumulative share <= 90%
    - 'C': Cumulative share > 90%

    Parameters
    ----------
    df : pd.DataFrame
        Inventory DataFrame containing 'annual_consumption_value' (or columns to compute it).
    a_threshold : float, default=70.0
        Cumulative percentage threshold for Class A items (70.0 or 0.70).
    b_threshold : float, default=90.0
        Cumulative percentage threshold for Class B items (90.0 or 0.90).
    value_column : str, default='annual_consumption_value'
        Target column representing annual monetary consumption value.

    Returns
    -------
    pd.DataFrame
        Sorted DataFrame containing cumulative metrics and assigned 'abc_class'.

    Raises
    ------
    ValueError
        If DataFrame is missing required consumption value column and cannot compute it,
        or if consumption values contain negative numbers.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input 'df' must be a pandas DataFrame.")

    if df.empty:
        empty_res = df.copy()
        for col in [value_column, "cumulative_consumption_value", "cumulative_percentage", "cumulative_share", "abc_class"]:
            if col not in empty_res.columns:
                empty_res[col] = pd.Series(dtype=object)
        return empty_res

    res_df = df.copy()

    # Resolve value column if missing
    if value_column not in res_df.columns:
        if "annual_demand_value" in res_df.columns:
            res_df[value_column] = res_df["annual_demand_value"]
        elif "annual_demand" in res_df.columns and "unit_cost" in res_df.columns:
            res_df[value_column] = res_df["annual_demand"] * res_df["unit_cost"]
        elif "avg_daily_demand" in res_df.columns and "unit_cost" in res_df.columns:
            res_df[value_column] = res_df["avg_daily_demand"] * 365.0 * res_df["unit_cost"]
        else:
            raise ValueError(
                f"Column '{value_column}' not found and cannot be computed from DataFrame."
            )

    # Validate non-negative consumption value
    res_df[value_column] = pd.to_numeric(res_df[value_column], errors="coerce").fillna(0.0)
    if (res_df[value_column] < 0).any():
        raise ValueError(f"Column '{value_column}' cannot contain negative values.")

    # Normalize threshold scales (supports both 0.70 and 70.0)
    a_pct = a_threshold * 100.0 if a_threshold <= 1.0 else a_threshold
    b_pct = b_threshold * 100.0 if b_threshold <= 1.0 else b_threshold

    if a_pct >= b_pct or a_pct <= 0 or b_pct >= 100:
        raise ValueError(f"Invalid thresholds: 0 < a_threshold ({a_pct}%) < b_threshold ({b_pct}%) < 100 expected.")

    # Sort descending by value with deterministic tie-breaking by sku_id
    sort_cols = [value_column]
    ascending_list = [False]
    if "sku_id" in res_df.columns:
        sort_cols.append("sku_id")
        ascending_list.append(True)
    res_df = res_df.sort_values(by=sort_cols, ascending=ascending_list).reset_index(drop=True)

    total_val = float(res_df[value_column].sum())

    if total_val <= 0:
        res_df["cumulative_consumption_value"] = 0.0
        res_df["cumulative_percentage"] = 0.0
        res_df["cumulative_share"] = 0.0
        res_df["abc_class"] = "C"
        return res_df

    res_df["cumulative_consumption_value"] = res_df[value_column].cumsum()
    res_df["cumulative_percentage"] = (res_df["cumulative_consumption_value"] / total_val) * 100.0
    res_df["cumulative_share"] = res_df["cumulative_percentage"] / 100.0
    res_df["annual_demand_value"] = res_df[value_column]

    conditions = [
        res_df["cumulative_percentage"] <= a_pct,
        (res_df["cumulative_percentage"] > a_pct) & (res_df["cumulative_percentage"] <= b_pct),
        res_df["cumulative_percentage"] > b_pct,
    ]
    choices = ["A", "B", "C"]
    res_df["abc_class"] = np.select(conditions, choices, default="C")

    # If first item exceeds a_pct, ensure at least top item is Class A
    if len(res_df) > 0 and (res_df["abc_class"] == "A").sum() == 0 and total_val > 0:
        res_df.loc[0, "abc_class"] = "A"

    return res_df


def perform_xyz_analysis(
    df: pd.DataFrame,
    x_threshold: float = 0.20,
    y_threshold: float = 0.50,
    cv_column: str = "demand_cv",
) -> pd.DataFrame:
    """
    Perform XYZ classification based on demand predictability (Coefficient of Variation).

    Calculates Coefficient of Variation (CV) protected against division by zero:
        CV = demand_std_dev / max(avg_daily_demand, 1e-4)

    Assigns XYZ classes:
    - 'X': CV <= 0.20 (Very predictable, constant demand)
    - 'Y': 0.20 < CV <= 0.50 (Moderate demand variability)
    - 'Z': CV > 0.50 (High demand volatility / erratic demand)

    Parameters
    ----------
    df : pd.DataFrame
        Inventory DataFrame containing 'demand_std_dev' and 'avg_daily_demand' (or existing CV column).
    x_threshold : float, default=0.20
        Upper CV limit for Class X.
    y_threshold : float, default=0.50
        Upper CV limit for Class Y.
    cv_column : str, default='demand_cv'
        Target column name for demand coefficient of variation.

    Returns
    -------
    pd.DataFrame
        DataFrame with computed 'demand_cv', 'cv', and 'xyz_class'.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input 'df' must be a pandas DataFrame.")

    if df.empty:
        empty_res = df.copy()
        empty_res[cv_column] = pd.Series(dtype=float)
        empty_res["cv"] = pd.Series(dtype=float)
        empty_res["xyz_class"] = pd.Series(dtype=object)
        return empty_res

    res_df = df.copy()

    # Calculate CV protected against zero division
    if cv_column not in res_df.columns:
        if "demand_std_dev" in res_df.columns and "avg_daily_demand" in res_df.columns:
            res_df["demand_std_dev"] = pd.to_numeric(res_df["demand_std_dev"], errors="coerce").fillna(0.1)
            res_df["avg_daily_demand"] = pd.to_numeric(res_df["avg_daily_demand"], errors="coerce").fillna(0.0)

            if (res_df["demand_std_dev"] < 0).any():
                raise ValueError("Column 'demand_std_dev' cannot contain negative values.")

            denom = np.maximum(res_df["avg_daily_demand"], 1e-4)
            res_df[cv_column] = res_df["demand_std_dev"] / denom
        elif "cv" in res_df.columns:
            res_df[cv_column] = pd.to_numeric(res_df["cv"], errors="coerce")
        else:
            raise ValueError(
                f"Column '{cv_column}' not found and cannot be computed: missing 'demand_std_dev' or 'avg_daily_demand'."
            )
    else:
        res_df[cv_column] = pd.to_numeric(res_df[cv_column], errors="coerce").fillna(0.51)

    res_df["cv"] = res_df[cv_column]

    conditions = [
        res_df[cv_column] <= x_threshold,
        (res_df[cv_column] > x_threshold) & (res_df[cv_column] <= y_threshold),
        res_df[cv_column] > y_threshold,
    ]
    choices = ["X", "Y", "Z"]
    res_df["xyz_class"] = np.select(conditions, choices, default="Z")

    return res_df


def generate_abc_xyz_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cross-tabulate ABC and XYZ classifications into a comprehensive 9-quadrant summary.

    Produces a structured summary table for all 9 quadrants ('AX', 'AY', 'AZ', 'BX',
    'BY', 'BZ', 'CX', 'CY', 'CZ') reporting SKU counts, total stock value, percentage
    of portfolio valuation, and strategic replenishment recommendations.
    Guarantees all 9 quadrants are included even when some have 0 SKUs.

    Parameters
    ----------
    df : pd.DataFrame
        Inventory DataFrame.

    Returns
    -------
    pd.DataFrame
        Summary table indexed by quadrant ('AX' .. 'CZ').
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input 'df' must be a pandas DataFrame.")

    res_df = df.copy()

    # Ensure ABC classification exists
    if "abc_class" not in res_df.columns:
        res_df = perform_abc_analysis(res_df)

    # Ensure XYZ classification exists
    if "xyz_class" not in res_df.columns:
        res_df = perform_xyz_analysis(res_df)

    res_df["abc_xyz"] = res_df["abc_class"].astype(str) + res_df["xyz_class"].astype(str)

    # Calculate item stock value
    if "current_inventory_value" in res_df.columns:
        stock_value = pd.to_numeric(res_df["current_inventory_value"], errors="coerce").fillna(0.0)
    elif "current_stock" in res_df.columns and "unit_cost" in res_df.columns:
        stock_value = pd.to_numeric(res_df["current_stock"], errors="coerce").fillna(0.0) * pd.to_numeric(res_df["unit_cost"], errors="coerce").fillna(0.0)
    else:
        stock_value = pd.Series(0.0, index=res_df.index)

    res_df["_quadrant_stock_value"] = stock_value
    total_portfolio_value = float(res_df["_quadrant_stock_value"].sum())

    rows: List[Dict[str, Union[str, int, float]]] = []
    for abc, xyz in ABC_XYZ_QUADRANTS:
        quad_id = f"{abc}{xyz}"
        quad_subset = res_df[(res_df["abc_class"] == abc) & (res_df["xyz_class"] == xyz)]
        sku_count = int(len(quad_subset))
        quad_value = float(quad_subset["_quadrant_stock_value"].sum())
        value_pct = (quad_value / total_portfolio_value * 100.0) if total_portfolio_value > 0 else 0.0
        recommendation = STRATEGY_MAP.get(quad_id, "Standard Replenishment")

        rows.append({
            "abc_class": abc,
            "xyz_class": xyz,
            "abc_xyz": quad_id,
            "count": sku_count,
            "sku_count": sku_count,
            "total_stock_value": round(quad_value, 2),
            "stock_value_pct": round(value_pct, 2),
            "strategic_recommendation": recommendation,
            "recommendation": recommendation,
            "replenishment_strategy": recommendation,
        })

    summary_df = pd.DataFrame(rows)
    summary_df.index = summary_df["abc_xyz"]
    return summary_df


# ---------------------------------------------------------------------------
# Backward Compatibility Wrappers for Existing Codebase and Tests
# ---------------------------------------------------------------------------

def calculate_abc_classification(
    df: pd.DataFrame,
    value_column: str = "annual_demand_value",
    a_threshold: float = 0.80,
    b_threshold: float = 0.95,
) -> pd.DataFrame:
    """Backward-compatible wrapper for perform_abc_analysis with legacy threshold defaults."""
    target_df = df.copy()
    if value_column in target_df.columns and "annual_consumption_value" not in target_df.columns:
        target_df["annual_consumption_value"] = target_df[value_column]

    return perform_abc_analysis(
        df=target_df,
        a_threshold=a_threshold,
        b_threshold=b_threshold,
        value_column="annual_consumption_value" if "annual_consumption_value" in target_df.columns else value_column,
    )


def calculate_xyz_classification(
    df: pd.DataFrame,
    cv_column: str = "demand_cv",
    x_threshold: float = 0.20,
    y_threshold: float = 0.50,
) -> pd.DataFrame:
    """Backward-compatible wrapper for perform_xyz_analysis."""
    return perform_xyz_analysis(
        df=df,
        x_threshold=x_threshold,
        y_threshold=y_threshold,
        cv_column=cv_column,
    )


def compute_abc_xyz_matrix(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Computes joint ABC-XYZ matrix and strategic policy recommendations.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        1. Augmented DataFrame with 'abc_xyz' segment and recommended management strategy.
        2. Cross-tabulation summary matrix (count).
    """
    res_df = calculate_abc_classification(df)
    res_df = calculate_xyz_classification(res_df)

    res_df["abc_xyz"] = res_df["abc_class"] + res_df["xyz_class"]
    res_df["replenishment_strategy"] = res_df["abc_xyz"].map(STRATEGY_MAP).fillna("Standard Replenishment")

    crosstab_count = pd.crosstab(
        res_df["abc_class"],
        res_df["xyz_class"],
        values=res_df["sku_id"] if "sku_id" in res_df.columns else res_df.index,
        aggfunc="count",
    ).fillna(0).astype(int)

    return res_df, crosstab_count

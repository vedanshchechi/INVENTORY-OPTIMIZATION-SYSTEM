"""
Data Loader and Schema Validation Module for Inventory Optimization.

Supports both single-file CSV ingestion and multi-table ingestion from the
Kaggle 'Retail Sales and Inventory Dataset' (sku_master, sales_daily, inventory_snapshots).
"""

from dataclasses import dataclass
import io
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class InventoryItemSchema:
    """Canonical schema specification and bounds for inventory items."""

    REQUIRED_COLUMNS: tuple = (
        "sku_id",
        "sku_name",
        "category",
        "unit_cost",
        "holding_cost_rate",
        "ordering_cost",
        "avg_daily_demand",
        "demand_std_dev",
        "avg_lead_time_days",
        "lead_time_std_dev",
        "current_stock",
        "current_reorder_qty",
    )

    CRITICAL_ANALYTICAL_COLUMNS: tuple = (
        "sku_id",
        "category",
        "unit_cost",
        "holding_cost_rate",
        "ordering_cost",
        "avg_daily_demand",
        "demand_std_dev",
        "avg_lead_time_days",
        "lead_time_std_dev",
        "current_stock",
        "current_reorder_qty",
        "annual_demand",
        "unit_holding_cost",
        "annual_consumption_value",
    )

    CATEGORIES: tuple = (
        "Furnishings",
        "Storage",
        "Decor",
        "Bedding",
        "Small Appliances",
        "Electronics",
        "Apparel",
        "Industrial Parts",
        "Healthcare Supplies",
    )


REQUIRED_NUMERIC_COLUMNS: tuple = (
    "unit_cost",
    "avg_daily_demand",
    "demand_std_dev",
    "avg_lead_time_days",
    "lead_time_std_dev",
    "current_stock",
    "holding_cost_rate",
    "ordering_cost",
)


def _find_kaggle_dataset_dir(base_path: Optional[Union[str, Path]] = None) -> Optional[Path]:
    """Locate the directory containing multi-table raw Kaggle CSV files."""
    repo_root = Path(__file__).resolve().parent.parent
    candidates: List[Path] = []

    if base_path is not None:
        p = Path(base_path)
        candidates.append(p)
        if not p.is_absolute():
            candidates.append(repo_root / p)
    else:
        candidates.extend([
            Path.cwd() / "data" / "Retail Sales and Inventory Dataset",
            repo_root / "data" / "Retail Sales and Inventory Dataset",
            Path.cwd() / "data",
            repo_root / "data",
        ])

    required_files = {"sku_master.csv", "sales_daily.csv", "inventory_snapshots.csv"}
    for candidate in candidates:
        if candidate.is_dir():
            existing = {f.name for f in candidate.iterdir() if f.is_file()}
            if required_files.issubset(existing):
                return candidate
    return None


def load_raw_kaggle_data(base_path: Optional[Union[str, Path]] = None) -> pd.DataFrame:
    """
    Ingest, clean, and merge multi-table raw Retail Sales and Inventory Dataset.

    Loads and processes:
    - sku_master.csv: Clean whitespace, standardize category casing and spelling.
    - sales_daily.csv: Deduplicate, handle negative/missing returns, compute demand statistics.
    - inventory_snapshots.csv: Impute missing lead times, compute lead time stats and latest stock.

    Parameters
    ----------
    base_path : str or Path, optional
        Folder path containing the CSV files. Auto-detects if None.

    Returns
    -------
    pd.DataFrame
        Enriched DataFrame with unified inventory and demand metrics.
    """
    data_dir = _find_kaggle_dataset_dir(base_path)
    if data_dir is None:
        # Fallback to single CSV benchmark file if multi-table directory not found
        repo_root = Path(__file__).resolve().parent.parent
        fallback_candidates = [
            Path.cwd() / "data" / "sample_inventory_data.csv",
            repo_root / "data" / "sample_inventory_data.csv",
        ]
        for fb in fallback_candidates:
            if fb.is_file():
                logger.info(f"Kaggle multi-table dataset not found. Falling back to {fb}")
                return _load_single_csv(fb)
        raise FileNotFoundError(
            "Could not locate Retail Sales and Inventory Dataset or fallback sample_inventory_data.csv."
        )

    # 1. Ingest & Clean sku_master.csv
    sku_master_path = data_dir / "sku_master.csv"
    df_skus = pd.read_csv(sku_master_path)
    df_skus["sku_id"] = df_skus["sku_id"].astype(str).str.strip()

    # Standardize category casing and unify spelling variants
    category_series = df_skus["category"].astype(str).str.strip().str.title()
    category_map = {
        "Décor": "Decor",
        "Furnishing": "Furnishings",
    }
    df_skus["category"] = category_series.replace(category_map)
    df_skus["unit_cost"] = pd.to_numeric(df_skus["unit_cost"], errors="coerce")
    if (df_skus["unit_cost"] <= 0).any() or df_skus["unit_cost"].isna().any():
        raise ValueError("Invalid non-positive or NaN unit_cost values found in sku_master.csv")

    sku_cols = ["sku_id", "category", "unit_cost"]
    if "sku_name" in df_skus.columns:
        sku_cols.append("sku_name")
    df_skus_clean = df_skus[sku_cols].copy()
    if "sku_name" not in df_skus_clean.columns:
        df_skus_clean["sku_name"] = df_skus_clean["sku_id"] + " (" + df_skus_clean["category"] + ")"

    # 2. Ingest & Clean sales_daily.csv
    sales_path = data_dir / "sales_daily.csv"
    df_sales = pd.read_csv(sales_path)
    df_sales = df_sales.drop_duplicates()
    df_sales["sku_id"] = df_sales["sku_id"].astype(str).str.strip()
    df_sales["date"] = pd.to_datetime(df_sales["date"], errors="coerce")
    df_sales["units_sold"] = pd.to_numeric(df_sales["units_sold"], errors="coerce").fillna(0.0)

    # Filter out invalid / negative returns
    df_sales = df_sales[df_sales["units_sold"] >= 0.0]

    # Aggregate per sku_id
    sales_agg = df_sales.groupby("sku_id")["units_sold"].agg(
        avg_daily_demand="mean",
        demand_std_dev=lambda s: s.std(),
    ).reset_index()
    sales_agg["demand_std_dev"] = sales_agg["demand_std_dev"].fillna(0.1)
    sales_agg["demand_std_dev"] = np.where(sales_agg["demand_std_dev"] <= 0, 0.1, sales_agg["demand_std_dev"])

    # 3. Ingest & Clean inventory_snapshots.csv
    snaps_path = data_dir / "inventory_snapshots.csv"
    df_snaps = pd.read_csv(snaps_path)
    df_snaps["sku_id"] = df_snaps["sku_id"].astype(str).str.strip()
    df_snaps["date"] = pd.to_datetime(df_snaps["date"], errors="coerce")
    df_snaps["lead_time_days"] = pd.to_numeric(df_snaps["lead_time_days"], errors="coerce")
    df_snaps["on_hand_units"] = pd.to_numeric(df_snaps["on_hand_units"], errors="coerce").fillna(0.0)
    df_snaps["reorder_point"] = pd.to_numeric(df_snaps["reorder_point"], errors="coerce").fillna(0.0)

    # Merge category to impute missing lead times
    snaps_with_cat = df_snaps.merge(df_skus_clean[["sku_id", "category"]], on="sku_id", how="left")
    global_median_lt = float(snaps_with_cat["lead_time_days"].dropna().median()) if not snaps_with_cat["lead_time_days"].dropna().empty else 14.0
    cat_medians_lt = snaps_with_cat.groupby("category")["lead_time_days"].median().to_dict()

    snaps_with_cat["lead_time_days"] = snaps_with_cat["lead_time_days"].fillna(
        snaps_with_cat["category"].map(cat_medians_lt)
    ).fillna(global_median_lt)

    # Group by sku_id to compute lead time statistics
    lt_metrics = snaps_with_cat.groupby("sku_id")["lead_time_days"].agg(
        avg_lead_time_days="mean",
        lead_time_std_dev=lambda s: s.std(),
    ).reset_index()
    lt_metrics["lead_time_std_dev"] = lt_metrics["lead_time_std_dev"].fillna(0.5)

    # Extract latest snapshot record for current stock and reorder point
    latest_snaps = snaps_with_cat.sort_values("date").groupby("sku_id").last().reset_index()
    latest_snaps = latest_snaps.rename(columns={
        "on_hand_units": "current_stock",
        "reorder_point": "current_reorder_qty",
    })[["sku_id", "current_stock", "current_reorder_qty"]]

    # 4. Merge all components on sku_id
    final_df = df_skus_clean.merge(sales_agg, on="sku_id", how="inner")
    final_df = final_df.merge(lt_metrics, on="sku_id", how="inner")
    final_df = final_df.merge(latest_snaps, on="sku_id", how="inner")

    # Supply chain policy constants
    final_df["holding_cost_rate"] = 0.20
    final_df["ordering_cost"] = 50.0

    # Ensure integer or float types
    final_df["current_stock"] = np.maximum(0, np.round(final_df["current_stock"]).astype(int))
    final_df["current_reorder_qty"] = np.maximum(0, np.round(final_df["current_reorder_qty"]).astype(int))

    # Derived baseline columns
    final_df["annual_demand"] = final_df["avg_daily_demand"] * 365.0
    final_df["unit_holding_cost"] = final_df["unit_cost"] * final_df["holding_cost_rate"]
    final_df["annual_consumption_value"] = final_df["annual_demand"] * final_df["unit_cost"]

    # Extended compatibility metrics for downstream engines
    final_df["annual_holding_cost_per_unit"] = final_df["unit_holding_cost"]
    final_df["annual_demand_value"] = final_df["annual_consumption_value"]
    final_df["current_inventory_value"] = final_df["current_stock"] * final_df["unit_cost"]
    final_df["demand_cv"] = final_df["demand_std_dev"] / np.maximum(final_df["avg_daily_demand"], 1e-4)
    final_df["lead_time_cv"] = final_df["lead_time_std_dev"] / np.maximum(final_df["avg_lead_time_days"], 1e-4)
    final_df["days_of_supply"] = final_df["current_stock"] / final_df["avg_daily_demand"].replace(0, 1e-6)

    return final_df


def _load_single_csv(file_path_or_buffer: Any) -> pd.DataFrame:
    """Validate and parse a single consolidated CSV file, buffer, or DataFrame."""
    if isinstance(file_path_or_buffer, pd.DataFrame):
        df = file_path_or_buffer.copy()
    elif isinstance(file_path_or_buffer, (str, Path)):
        path = Path(file_path_or_buffer)
        if not path.exists():
            alt_path = Path(__file__).resolve().parent.parent / file_path_or_buffer
            if alt_path.exists():
                path = alt_path
            else:
                raise FileNotFoundError(f"Inventory data file not found at: {file_path_or_buffer}")
        df = pd.read_csv(path)
    else:
        df = pd.read_csv(file_path_or_buffer)

    # Validate required numeric columns
    missing_cols = [col for col in REQUIRED_NUMERIC_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in dataset: {missing_cols}")

    df = df.copy()
    for col in REQUIRED_NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if df[list(REQUIRED_NUMERIC_COLUMNS)].isna().any().any():
        nan_counts = {
            col: int(df[col].isna().sum())
            for col in REQUIRED_NUMERIC_COLUMNS
            if df[col].isna().any()
        }
        raise ValueError(f"Dataset contains invalid non-numeric or NaN values in required columns: {nan_counts}")

    strictly_positive = [
        "unit_cost",
        "avg_daily_demand",
        "avg_lead_time_days",
        "holding_cost_rate",
        "ordering_cost",
    ]
    for col in strictly_positive:
        if (df[col] <= 0).any():
            raise ValueError(f"Column '{col}' must contain strictly positive values (> 0).")

    non_negative = [
        "current_stock",
        "demand_std_dev",
        "lead_time_std_dev",
    ]
    for col in non_negative:
        if (df[col] < 0).any():
            raise ValueError(f"{col} cannot be negative (must be >= 0).")

    # Derived baseline columns
    df["annual_demand"] = df["avg_daily_demand"] * 365.0
    df["unit_holding_cost"] = df["unit_cost"] * df["holding_cost_rate"]
    df["annual_consumption_value"] = df["annual_demand"] * df["unit_cost"]

    # Extended metrics
    df["annual_holding_cost_per_unit"] = df["unit_holding_cost"]
    df["annual_demand_value"] = df["annual_consumption_value"]
    df["current_inventory_value"] = df["current_stock"] * df["unit_cost"]
    df["demand_cv"] = df["demand_std_dev"] / np.maximum(df["avg_daily_demand"], 1e-4)
    df["lead_time_cv"] = df["lead_time_std_dev"] / np.maximum(df["avg_lead_time_days"], 1e-4)
    df["days_of_supply"] = df["current_stock"] / df["avg_daily_demand"].replace(0, 1e-6)

    if "sku_name" not in df.columns:
        df["sku_name"] = df["sku_id"] if "sku_id" in df.columns else "SKU"

    return df


def load_inventory_data(
    file_path_or_buffer: Optional[Union[str, Path, io.StringIO, io.BytesIO, pd.DataFrame, Any]] = None,
) -> pd.DataFrame:
    """
    Load inventory data from uploaded CSV/buffer or auto-load raw Kaggle dataset.

    Parameters
    ----------
    file_path_or_buffer : str, Path, buffer, pd.DataFrame, optional
        If provided, parses and validates the single CSV file or buffer.
        If None, automatically invokes load_raw_kaggle_data() to process multi-table dataset.

    Returns
    -------
    pd.DataFrame
        Standardized DataFrame containing all critical analytical and operational columns.
    """
    if file_path_or_buffer is not None:
        df = _load_single_csv(file_path_or_buffer)
    else:
        df = load_raw_kaggle_data()

    # Ensure presence of all required columns
    expected_cols = [
        "sku_id",
        "category",
        "unit_cost",
        "holding_cost_rate",
        "ordering_cost",
        "avg_daily_demand",
        "demand_std_dev",
        "avg_lead_time_days",
        "lead_time_std_dev",
        "current_stock",
        "current_reorder_qty",
        "annual_demand",
        "unit_holding_cost",
        "annual_consumption_value",
    ]
    for col in expected_cols:
        if col not in df.columns:
            if col == "current_reorder_qty":
                df[col] = df.get("reorder_point", 100)
            elif col == "category":
                df[col] = "General"
            elif col == "sku_id":
                df[col] = [f"SKU-{i+1}" for i in range(len(df))]

    return df


class InventoryDataLoader:
    """Handles loading, validation, and enrichment of inventory data."""

    def __init__(self, data_path: Optional[Union[Path, str]] = None, operational_days_per_year: int = 365) -> None:
        self.data_path = Path(data_path) if data_path else None
        self.operational_days_per_year = operational_days_per_year
        self._raw_data: Optional[pd.DataFrame] = None
        self._processed_data: Optional[pd.DataFrame] = None

    def load_data(self, data_source: Optional[Union[Path, str, pd.DataFrame, Any]] = None) -> pd.DataFrame:
        """Load inventory data from multi-table dataset, single CSV, or DataFrame."""
        target = data_source if data_source is not None else self.data_path

        if isinstance(target, pd.DataFrame):
            missing_cols = [col for col in InventoryItemSchema.REQUIRED_COLUMNS if col not in target.columns]
            if missing_cols:
                raise ValueError(f"Missing required columns in dataset: {missing_cols}")

        df = load_inventory_data(target)

        missing_schema = [col for col in InventoryItemSchema.REQUIRED_COLUMNS if col not in df.columns]
        if missing_schema:
            raise ValueError(f"Missing required columns in dataset: {missing_schema}")

        self._raw_data = df.copy()
        self._processed_data = df
        return self._processed_data

    def get_summary_statistics(self) -> Dict[str, float]:
        """Calculates executive-level inventory portfolio KPI summary."""
        if self._processed_data is None:
            raise RuntimeError("Data has not been loaded. Call load_data() first.")

        df = self._processed_data
        return {
            "total_skus": int(len(df)),
            "total_inventory_value": float(df["current_inventory_value"].sum()),
            "total_annual_demand_value": float(df["annual_consumption_value"].sum()),
            "average_unit_cost": float(df["unit_cost"].mean()),
            "average_lead_time_days": float(df["avg_lead_time_days"].mean()),
            "total_current_stock_units": int(df["current_stock"].sum()),
            "categories_count": int(df["category"].nunique()) if "category" in df.columns else 0,
        }

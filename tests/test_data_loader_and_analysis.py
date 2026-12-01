"""
Tests for load_inventory_data, load_raw_kaggle_data, perform_abc_analysis,
perform_xyz_analysis, and generate_abc_xyz_summary.
"""

import io
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.data_loader import (
    REQUIRED_NUMERIC_COLUMNS,
    InventoryItemSchema,
    load_inventory_data,
    load_raw_kaggle_data,
)
from src.inventory_analysis import (
    generate_abc_xyz_summary,
    perform_abc_analysis,
    perform_xyz_analysis,
)


@pytest.fixture
def valid_inventory_csv_string():
    return """sku_id,unit_cost,avg_daily_demand,demand_std_dev,avg_lead_time_days,lead_time_std_dev,current_stock,holding_cost_rate,ordering_cost
SKU-A1,100.0,10.0,1.0,5.0,0.5,50,0.20,40.0
SKU-A2,200.0,5.0,0.8,7.0,1.0,20,0.25,50.0
SKU-B1,50.0,8.0,2.5,4.0,0.8,40,0.15,30.0
SKU-C1,10.0,20.0,12.0,10.0,2.0,100,0.10,20.0
"""


# =====================================================================
# Tests for load_inventory_data & load_raw_kaggle_data
# =====================================================================

def test_load_inventory_data_default_kaggle():
    """Verify default call auto-loads the multi-table Kaggle dataset (200 SKUs)."""
    df = load_inventory_data()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 200

    # Critical analytical columns must all be present without NaNs
    for col in InventoryItemSchema.CRITICAL_ANALYTICAL_COLUMNS:
        assert col in df.columns
        assert not df[col].isna().any(), f"NaN detected in column {col}"

    # Verify derived baseline columns
    expected_annual_demand = df["avg_daily_demand"] * 365.0
    pd.testing.assert_series_equal(df["annual_demand"], expected_annual_demand, check_names=False)

    expected_unit_holding_cost = df["unit_cost"] * df["holding_cost_rate"]
    pd.testing.assert_series_equal(df["unit_holding_cost"], expected_unit_holding_cost, check_names=False)

    expected_consumption_val = df["annual_demand"] * df["unit_cost"]
    pd.testing.assert_series_equal(df["annual_consumption_value"], expected_consumption_val, check_names=False)


def test_load_raw_kaggle_data_cleaning_and_categories():
    """Verify category title-casing, spelling unification, and clean aggregation."""
    df = load_raw_kaggle_data()
    assert len(df) == 200

    # Ensure Décor and Furnishing variants are unified
    unique_cats = set(df["category"].unique())
    assert "Décor" not in unique_cats
    assert "Furnishing" not in unique_cats
    assert "Decor" in unique_cats
    assert "Furnishings" in unique_cats

    # Verify all positive demands and valid lead times
    assert (df["avg_daily_demand"] > 0).all()
    assert (df["demand_std_dev"] > 0).all()
    assert (df["avg_lead_time_days"] > 0).all()
    assert (df["current_stock"] >= 0).all()


def test_load_inventory_data_single_csv_file():
    """Verify loading from single CSV path fallback (60 SKUs)."""
    single_csv_path = Path(__file__).resolve().parent.parent / "data" / "sample_inventory_data.csv"
    df = load_inventory_data(single_csv_path)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 60
    assert "annual_demand" in df.columns
    assert "unit_holding_cost" in df.columns
    assert "annual_consumption_value" in df.columns


def test_load_inventory_data_from_buffer(valid_inventory_csv_string):
    """Verify loading from an in-memory buffer (io.StringIO)."""
    buf = io.StringIO(valid_inventory_csv_string)
    df = load_inventory_data(buf)
    assert len(df) == 4

    row0 = df.iloc[0]
    assert row0["annual_demand"] == 3650.0
    assert row0["unit_holding_cost"] == 20.0
    assert row0["annual_consumption_value"] == 365000.0


def test_load_inventory_data_missing_column():
    """Verify ValueError is raised if any required numeric column is missing in single CSV."""
    csv_missing = """sku_id,avg_daily_demand,demand_std_dev,avg_lead_time_days,lead_time_std_dev,current_stock,holding_cost_rate,ordering_cost
SKU-1,10.0,1.0,5.0,0.5,50,0.20,40.0
"""
    with pytest.raises(ValueError, match="Missing required columns"):
        load_inventory_data(io.StringIO(csv_missing))


def test_load_inventory_data_non_numeric_values():
    """Verify ValueError is raised when required numeric columns contain invalid non-numeric data."""
    csv_invalid = """sku_id,unit_cost,avg_daily_demand,demand_std_dev,avg_lead_time_days,lead_time_std_dev,current_stock,holding_cost_rate,ordering_cost
SKU-1,abc,10.0,1.0,5.0,0.5,50,0.20,40.0
"""
    with pytest.raises(ValueError, match="non-numeric or NaN values"):
        load_inventory_data(io.StringIO(csv_invalid))


@pytest.mark.parametrize("col,invalid_val", [
    ("unit_cost", 0.0),
    ("unit_cost", -5.0),
    ("avg_daily_demand", 0.0),
    ("avg_daily_demand", -2.0),
    ("avg_lead_time_days", 0.0),
    ("avg_lead_time_days", -1.0),
    ("holding_cost_rate", 0.0),
    ("holding_cost_rate", -0.1),
    ("ordering_cost", 0.0),
    ("ordering_cost", -20.0),
])
def test_load_inventory_data_strictly_positive_validation(col, invalid_val):
    """Verify ValueError is raised for non-positive values where strictly positive is expected."""
    base_data = {
        "unit_cost": [10.0],
        "avg_daily_demand": [5.0],
        "demand_std_dev": [1.0],
        "avg_lead_time_days": [3.0],
        "lead_time_std_dev": [0.5],
        "current_stock": [10],
        "holding_cost_rate": [0.2],
        "ordering_cost": [30.0],
    }
    base_data[col] = [invalid_val]
    df_invalid = pd.DataFrame(base_data)

    with pytest.raises(ValueError, match="strictly positive"):
        load_inventory_data(df_invalid)


@pytest.mark.parametrize("col", ["current_stock", "demand_std_dev", "lead_time_std_dev"])
def test_load_inventory_data_non_negative_validation(col):
    """Verify ValueError is raised if non-negative columns have negative values."""
    base_data = {
        "unit_cost": [10.0],
        "avg_daily_demand": [5.0],
        "demand_std_dev": [1.0],
        "avg_lead_time_days": [3.0],
        "lead_time_std_dev": [0.5],
        "current_stock": [10],
        "holding_cost_rate": [0.2],
        "ordering_cost": [30.0],
    }
    base_data[col] = [-1.0]
    df_invalid = pd.DataFrame(base_data)

    with pytest.raises(ValueError, match="cannot be negative"):
        load_inventory_data(df_invalid)


# =====================================================================
# Tests for perform_abc_analysis
# =====================================================================

def test_perform_abc_analysis_ranking_and_classes():
    """
    Test ABC classification with 70% / 20% / 10% thresholds.
    Item 1: 700 (70%) -> 'A'
    Item 2: 200 (cum 900, 90%) -> 'B'
    Item 3: 100 (cum 1000, 100%) -> 'C'
    """
    df = pd.DataFrame({
        "sku_id": ["Item2", "Item3", "Item1"],
        "annual_consumption_value": [200.0, 100.0, 700.0],
    })
    res = perform_abc_analysis(df)

    assert list(res["sku_id"]) == ["Item1", "Item2", "Item3"]
    assert list(res["annual_consumption_value"]) == [700.0, 200.0, 100.0]
    assert pytest.approx(res.loc[0, "cumulative_percentage"]) == 70.0
    assert pytest.approx(res.loc[1, "cumulative_percentage"]) == 90.0
    assert pytest.approx(res.loc[2, "cumulative_percentage"]) == 100.0
    assert list(res["abc_class"]) == ["A", "B", "C"]


def test_perform_abc_analysis_single_large_item():
    """If the first item alone exceeds 70%, it must still be assigned 'A'."""
    df = pd.DataFrame({
        "sku_id": ["HugeItem", "TinyItem"],
        "annual_consumption_value": [850.0, 150.0],
    })
    res = perform_abc_analysis(df)
    assert res.loc[0, "abc_class"] == "A"
    assert res.loc[1, "abc_class"] == "C"


def test_perform_abc_analysis_ties_and_zeros():
    """Verify deterministic tie handling and handling of zero consumption items."""
    df = pd.DataFrame({
        "sku_id": ["SKU-Z", "SKU-A", "SKU-B"],
        "annual_consumption_value": [0.0, 100.0, 100.0],
    })
    res = perform_abc_analysis(df)
    assert list(res["sku_id"]) == ["SKU-A", "SKU-B", "SKU-Z"]
    assert res.loc[2, "abc_class"] == "C"


def test_perform_abc_analysis_negative_value_raises():
    """Verify ValueError is raised if consumption value is negative."""
    df = pd.DataFrame({
        "sku_id": ["Item1"],
        "annual_consumption_value": [-100.0],
    })
    with pytest.raises(ValueError, match="cannot contain negative"):
        perform_abc_analysis(df)


# =====================================================================
# Tests for perform_xyz_analysis
# =====================================================================

def test_perform_xyz_analysis_classes():
    """
    Test XYZ classification based on CV = demand_std_dev / avg_daily_demand:
    X: CV <= 0.20
    Y: 0.20 < CV <= 0.50
    Z: CV > 0.50
    """
    df = pd.DataFrame({
        "sku_id": ["SKU-X1", "SKU-X2", "SKU-Y1", "SKU-Y2", "SKU-Z1"],
        "avg_daily_demand": [100.0, 100.0, 100.0, 100.0, 100.0],
        "demand_std_dev": [10.0, 20.0, 20.1, 50.0, 50.1],
    })
    res = perform_xyz_analysis(df)

    expected_cv = [0.10, 0.20, 0.201, 0.50, 0.501]
    np.testing.assert_allclose(res["demand_cv"].values, expected_cv, rtol=1e-5)
    assert list(res["xyz_class"]) == ["X", "X", "Y", "Y", "Z"]


def test_perform_xyz_analysis_zero_demand_protection():
    """Protect against zero division when avg_daily_demand is 0.0."""
    df = pd.DataFrame({
        "sku_id": ["SKU-Zero"],
        "avg_daily_demand": [0.0],
        "demand_std_dev": [1.0],
    })
    res = perform_xyz_analysis(df)
    # CV = 1.0 / 1e-4 = 10,000 -> Class Z
    assert res.loc[0, "xyz_class"] == "Z"
    assert res.loc[0, "demand_cv"] >= 1000.0


# =====================================================================
# Tests for generate_abc_xyz_summary
# =====================================================================

def test_generate_abc_xyz_summary_on_kaggle_data():
    """Verify summary table cross-tabulation across all 9 quadrants on Kaggle dataset."""
    df = load_inventory_data()
    summary = generate_abc_xyz_summary(df)

    expected_quadrants = ["AX", "AY", "AZ", "BX", "BY", "BZ", "CX", "CY", "CZ"]
    assert list(summary["abc_xyz"]) == expected_quadrants
    assert len(summary) == 9

    for col in ["abc_class", "xyz_class", "abc_xyz", "count", "sku_count", "total_stock_value", "strategic_recommendation"]:
        assert col in summary.columns

    # Sum of counts across all 9 quadrants must equal total SKUs (200)
    assert summary["count"].sum() == 200
    assert summary["sku_count"].sum() == 200

    expected_total_value = (df["current_stock"] * df["unit_cost"]).sum()
    assert pytest.approx(summary["total_stock_value"].sum(), 0.01) == expected_total_value

    for _, row in summary.iterrows():
        assert isinstance(row["strategic_recommendation"], str)
        assert len(row["strategic_recommendation"]) > 10


def test_generate_abc_xyz_summary_with_empty_quadrants():
    """Verify all 9 quadrants are present even if some quadrants have 0 SKUs."""
    df = pd.DataFrame({
        "unit_cost": [100.0],
        "avg_daily_demand": [10.0],
        "demand_std_dev": [1.0],
        "avg_lead_time_days": [5.0],
        "lead_time_std_dev": [1.0],
        "current_stock": [20],
        "holding_cost_rate": [0.20],
        "ordering_cost": [50.0],
    })
    df_loaded = load_inventory_data(df)
    summary = generate_abc_xyz_summary(df_loaded)

    assert len(summary) == 9
    assert summary.loc["AX", "count"] == 1
    assert summary.loc["AX", "total_stock_value"] == 2000.0
    assert summary.loc["CZ", "count"] == 0
    assert summary.loc["CZ", "total_stock_value"] == 0.0
    assert "strategic_recommendation" in summary.columns

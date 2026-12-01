"""
Pipeline Verification Script for Multi-Table Retail Sales & Inventory Dataset.

Verifies end-to-end data ingestion, schema enforcement, clean-state assertions,
and ABC-XYZ portfolio stratification.
"""

import sys
from pathlib import Path
import pandas as pd

# Add project root to sys.path to allow running directly
repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.data_loader import InventoryItemSchema, load_inventory_data
from src.inventory_analysis import (
    generate_abc_xyz_summary,
    perform_abc_analysis,
    perform_xyz_analysis,
)


def verify_pipeline() -> pd.DataFrame:
    """Execute end-to-end data verification and return processed DataFrame."""
    print("=" * 70)
    print("🚀 STARTING SUPPLY CHAIN DATA PIPELINE VERIFICATION")
    print("=" * 70)

    # 1. Load multi-table dataset
    print("\n[Step 1] Loading inventory dataset via load_inventory_data()...")
    df = load_inventory_data()
    print(f"✅ Successfully loaded {len(df)} SKUs with {len(df.columns)} columns.")

    # 2. Assert no NaN values exist across critical analytical columns
    critical_columns = list(InventoryItemSchema.CRITICAL_ANALYTICAL_COLUMNS)
    print(f"\n[Step 2] Validating zero NaNs across {len(critical_columns)} critical analytical columns:")
    print(f"  {critical_columns}")

    missing_cols = [c for c in critical_columns if c not in df.columns]
    assert not missing_cols, f"❌ Pipeline Failure: Missing critical columns: {missing_cols}"

    nan_counts = df[critical_columns].isna().sum()
    total_nans = int(nan_counts.sum())
    assert total_nans == 0, f"❌ Pipeline Failure: Found NaN values in critical columns:\n{nan_counts[nan_counts > 0]}"
    print("✅ Assertion Passed: Zero NaN values detected across all critical columns.")

    # 3. Run ABC and XYZ analysis
    print("\n[Step 3] Running perform_abc_analysis() and perform_xyz_analysis()...")
    abc_df = perform_abc_analysis(df)
    analyzed_df = perform_xyz_analysis(abc_df)
    summary_df = generate_abc_xyz_summary(analyzed_df)

    assert "abc_class" in analyzed_df.columns, "❌ Missing abc_class column"
    assert "xyz_class" in analyzed_df.columns, "❌ Missing xyz_class column"
    print("✅ ABC-XYZ Stratification successfully completed.")

    # 4. Report statistics & 5-row preview
    print("\n" + "=" * 70)
    print("📊 PIPELINE EXECUTION SUMMARY & HEALTH REPORT")
    print("=" * 70)

    print(f"\n• Dataset Dimensions: {analyzed_df.shape[0]} SKUs × {analyzed_df.shape[1]} Columns")
    categories = sorted(analyzed_df["category"].unique())
    print(f"• Unique Product Categories ({len(categories)}): {', '.join(categories)}")

    print("\n• ABC Pareto Stratification (Consumption Value):")
    abc_counts = analyzed_df["abc_class"].value_counts()[["A", "B", "C"]]
    for cls_name, cnt in abc_counts.items():
        pct = (cnt / len(analyzed_df)) * 100.0
        print(f"   - Class {cls_name}: {cnt:>3} SKUs ({pct:>5.1f}%)")

    print("\n• XYZ Demand Volatility Stratification (Predictability):")
    xyz_counts = analyzed_df["xyz_class"].value_counts().reindex(["X", "Y", "Z"]).fillna(0).astype(int)
    for cls_name, cnt in xyz_counts.items():
        pct = (cnt / len(analyzed_df)) * 100.0
        print(f"   - Class {cls_name}: {cnt:>3} SKUs ({pct:>5.1f}%)")

    print("\n• ABC-XYZ 9-Box Matrix Cross-Tabulation:")
    crosstab_view = summary_df[["abc_xyz", "count", "total_stock_value", "stock_value_pct", "strategic_recommendation"]]
    print(crosstab_view.to_string(index=False))

    print("\n• Merged Data Preview (First 5 Rows):")
    preview_cols = [
        "sku_id",
        "category",
        "unit_cost",
        "avg_daily_demand",
        "demand_std_dev",
        "avg_lead_time_days",
        "current_stock",
        "annual_demand",
        "annual_consumption_value",
        "abc_class",
        "xyz_class",
    ]
    pd.set_option("display.max_columns", 15)
    pd.set_option("display.width", 120)
    print(analyzed_df[preview_cols].head(5).to_string(index=False))
    print("\n" + "=" * 70)
    print("✅ ALL PIPELINE INTEGRITY CHECKS PASSED SUCCESSFULLY!")
    print("=" * 70)

    return analyzed_df


if __name__ == "__main__":
    verify_pipeline()

"""
Inventory Optimization and Supply Chain Intelligence System.

A modular, production-grade supply chain inventory optimization platform
providing stochastic safety stock modeling, Wilson EOQ optimization,
multi-item constrained optimization, ABC/XYZ classification, and Monte Carlo simulation.
"""

from src.data_loader import (
    InventoryDataLoader,
    InventoryItemSchema,
    load_inventory_data,
    load_raw_kaggle_data,
)
from src.eoq import (
    calculate_eoq,
    calculate_eoq_cost_breakdown,
    compute_batch_eoq,
    compute_eoq_portfolio,
)
from src.inventory_analysis import (
    calculate_abc_classification,
    calculate_xyz_classification,
    compute_abc_xyz_matrix,
    generate_abc_xyz_summary,
    perform_abc_analysis,
    perform_xyz_analysis,
)
from src.optimization import (
    evaluate_cost_optimization,
    optimize_inventory_budget,
)
from src.reorder_engine import (
    ReorderRecommendationEngine,
    StockStatus,
    calculate_reorder_point,
    evaluate_inventory_health,
)
from src.safety_stock import (
    calculate_safety_stock,
    compute_safety_stock_portfolio,
    get_z_factor,
)
from src.simulation import simulate_inventory_trajectory

__version__ = "1.0.0"

__all__ = [
    "load_inventory_data",
    "load_raw_kaggle_data",
    "InventoryDataLoader",
    "InventoryItemSchema",
    "calculate_eoq",
    "calculate_eoq_cost_breakdown",
    "compute_batch_eoq",
    "compute_eoq_portfolio",
    "calculate_safety_stock",
    "calculate_reorder_point",
    "evaluate_inventory_health",
    "get_z_factor",
    "compute_safety_stock_portfolio",
    "perform_abc_analysis",
    "perform_xyz_analysis",
    "generate_abc_xyz_summary",
    "calculate_abc_classification",
    "calculate_xyz_classification",
    "compute_abc_xyz_matrix",
    "ReorderRecommendationEngine",
    "StockStatus",
    "evaluate_cost_optimization",
    "optimize_inventory_budget",
    "simulate_inventory_trajectory",
]

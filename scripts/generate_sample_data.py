#!/usr/bin/env python3
"""
Synthetic Benchmark Dataset Generator for Supply Chain Inventory Optimization.

Generates 60 realistic SKUs across 4 industrial categories with realistic
stochastic demand, lead times, cost structures, and stock levels.
Uses standard library 'csv' and 'random' for dependency-free execution,
with optional pandas support.
"""

import csv
from pathlib import Path
import random


def generate_benchmark_inventory_data(output_path: Path | str, seed: int = 42):
    """
    Generate synthetic benchmark inventory dataset.

    Parameters
    ----------
    output_path : Path or str
        Destination path for the output CSV file.
    seed : int, default=42
        Random seed for reproducibility.

    Returns
    -------
    list[dict]
        The generated benchmark records.
    """
    random.seed(seed)

    categories_and_items = {
        "Electronics": [
            "Lithium-Ion Battery Pack 5000mAh",
            "ARM Cortex-M4 Microcontroller IC",
            "OLED Display Module 128x64 I2C",
            "Industrial Power Supply 24V 10A",
            "High-Speed Optocoupler DIP-8",
            "Ceramic Capacitor Assortment 500V",
            "Dual-Channel MOSFET Driver",
            "Precision Op-Amp Low-Noise",
            "Step-Down Buck Regulator 5V 3A",
            "Solid State Relay 40A 240VAC",
            "MEMS 6-Axis IMU Sensor",
            "Brushless DC Motor Controller 36V",
            "Multilayer Ceramic Inductor Kit",
            "USB-C Power Delivery Controller",
            "Fast-Blow Ceramic Fuse 10A 250V",
        ],
        "Apparel": [
            "High-Visibility Reflective Safety Vest",
            "Heavy-Duty Flame-Resistant Work Shirt",
            "Merino Wool Thermal Base Layer",
            "Waterproof Breathable Rain Jacket",
            "Reinforced Steel-Toe Work Boots",
            "Kevlar Cut-Resistant Utility Gloves",
            "Polar Fleece Insulated Beanie",
            "Ripstop Cargo Tactical Pants",
            "Chemical-Resistant PVC Apron",
            "Anti-Static Cleanroom Lab Coat",
            "Insulated Winter Freezer Bib Overall",
            "Moisture-Wicking Athletic Work Polo",
            "Heavyweight Cotton Canvas Dungarees",
            "Non-Slip Waterproof Overshoes",
            "Breathable Mesh Cooling Hard Hat Liner",
        ],
        "Industrial Parts": [
            "Hydraulic O-Ring Nitrile 70A Durometer",
            "High-Torque Planetary Gearbox 10:1",
            "Pneumatic Solenoid Valve 5/2-Way 24V",
            "Tungsten Carbide 4-Flute End Mill 10mm",
            "Deep Groove Ball Bearing 608ZZ Chrome",
            "Cast Iron Flange Mounted Bearing 25mm",
            "Stainless Steel Hex Bolt M12x50 Gr 316",
            "Flexible Jaw Shaft Coupling 8x12mm",
            "Air Filter Pressure Regulator Lubricator",
            "Heavy-Duty Linear Rail Carriage 15mm",
            "Braided Stainless Hydraulic Hose 3/8\"",
            "EPDM Rubber Vibration Damping Pad",
            "Helical Compression Spring Spring-Steel",
            "High-Pressure Ball Valve 1/2\" NPT",
            "Timing Belt Neoprene HTD-5M 15mm Width",
        ],
        "Healthcare Supplies": [
            "Sterile Nitrile Surgical Gloves (Box 100)",
            "Digital Non-Contact Infrared Thermometer",
            "N95 Particulate Respirator (Pack 50)",
            "Gravity IV Administration Infusion Set",
            "Antiseptic Povidone-Iodine Prep Swabs",
            "Disposable Medical Face Shields (Box 25)",
            "Hypodermic Luer-Lok Syringes 5ml (Box 100)",
            "Elastic Crepe Compression Bandage 10cm",
            "Pulse Oximeter Fingertip Medical Grade",
            "Alcohol Prep Pads 70% Isopropyl (Box 200)",
            "Sterile Gauze Sponges 4x4 (Pack 50)",
            "Transparent Film Adhesive Dressing",
            "Suction Catheter 14Fr with Vent Control",
            "Blood Pressure Cuff Adult Double-Tube",
            "Biohazard Waste Disposal Bags 50L (Roll)",
        ],
    }

    category_profiles = {
        "Electronics": {
            "cost_range": (12.0, 380.0),
            "lead_time_range": (7, 28),
            "demand_range": (8, 95),
        },
        "Apparel": {
            "cost_range": (8.0, 160.0),
            "lead_time_range": (5, 22),
            "demand_range": (15, 140),
        },
        "Industrial Parts": {
            "cost_range": (6.5, 440.0),
            "lead_time_range": (4, 30),
            "demand_range": (5, 80),
        },
        "Healthcare Supplies": {
            "cost_range": (5.0, 220.0),
            "lead_time_range": (2, 18),
            "demand_range": (20, 150),
        },
    }

    records = []
    sku_counter = 1001

    for category, items in categories_and_items.items():
        profile = category_profiles[category]
        for name in items:
            sku_id = f"SKU-{sku_counter}"
            sku_counter += 1

            # Unit cost within $5.00 to $450.00
            cost_min, cost_max = profile["cost_range"]
            unit_cost = round(random.uniform(cost_min, cost_max), 2)
            unit_cost = max(5.00, min(450.00, unit_cost))

            # Annual holding cost rate between 0.15 and 0.25 (15% - 25%)
            holding_cost_rate = round(random.uniform(0.15, 0.25), 3)

            # Fixed ordering cost per order between $25.00 and $120.00
            ordering_cost = round(random.uniform(25.0, 120.0), 2)

            # Mean daily units sold between 5 and 150
            d_min, d_max = profile["demand_range"]
            avg_daily_demand = round(random.uniform(d_min, d_max), 1)
            avg_daily_demand = max(5.0, min(150.0, avg_daily_demand))

            # Demand standard deviation between 1.2 and 25.0
            raw_std = avg_daily_demand * random.uniform(0.12, 0.32)
            demand_std_dev = round(max(1.2, min(25.0, raw_std)), 2)

            # Supplier delivery lead time between 2 and 30 days
            lt_min, lt_max = profile["lead_time_range"]
            avg_lead_time_days = round(random.uniform(lt_min, lt_max), 1)
            avg_lead_time_days = max(2.0, min(30.0, avg_lead_time_days))

            # Lead time variance/std dev between 0.5 and 5.0 days
            raw_lt_std = avg_lead_time_days * random.uniform(0.10, 0.25)
            lead_time_std_dev = round(max(0.5, min(5.0, raw_lt_std)), 2)

            # On-hand inventory between 0 and 1,500 units
            stock_profile = random.random()
            expected_lead_demand = avg_daily_demand * avg_lead_time_days
            if stock_profile < 0.18:
                # Critical / Low stock scenario
                current_stock = int(random.uniform(0, max(5, expected_lead_demand * 0.4)))
            elif stock_profile < 0.70:
                # Operational stock
                current_stock = int(random.uniform(expected_lead_demand * 0.8, expected_lead_demand * 2.2))
            else:
                # Overstocked scenario
                current_stock = int(random.uniform(expected_lead_demand * 2.5, expected_lead_demand * 4.5))
            current_stock = max(0, min(1500, current_stock))

            # Legacy arbitrary batch reorder quantity (arbitrary historical values)
            legacy_days = random.randint(12, 28)
            current_reorder_qty = int(round((avg_daily_demand * legacy_days) / 10.0) * 10)
            current_reorder_qty = max(20, current_reorder_qty)

            records.append({
                "sku_id": sku_id,
                "sku_name": name,
                "category": category,
                "unit_cost": unit_cost,
                "holding_cost_rate": holding_cost_rate,
                "ordering_cost": ordering_cost,
                "avg_daily_demand": avg_daily_demand,
                "demand_std_dev": demand_std_dev,
                "avg_lead_time_days": avg_lead_time_days,
                "lead_time_std_dev": lead_time_std_dev,
                "current_stock": current_stock,
                "current_reorder_qty": current_reorder_qty,
            })

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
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
    ]

    with open(out_file, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print(f"Generated {len(records)} benchmark SKUs successfully at {out_file.resolve()}")
    return records


if __name__ == "__main__":
    target = Path(__file__).resolve().parent.parent / "data" / "sample_inventory_data.csv"
    generate_benchmark_inventory_data(target)

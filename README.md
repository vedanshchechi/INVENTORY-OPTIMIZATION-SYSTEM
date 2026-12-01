# 📦 Inventory Optimization & Supply Chain Intelligence Engine

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-FF4B4B.svg)](https://streamlit.io)
[![Plotly](https://img.shields.io/badge/Plotly-5.20+-3F4F75.svg)](https://plotly.com/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg)](https://www.docker.com/)
[![Tests Passing](https://img.shields.io/badge/pytest-55%20passed-brightgreen.svg)](https://docs.pytest.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An enterprise-grade supply chain intelligence and inventory optimization platform designed to balance **working capital**, **operational ordering costs**, and **customer service level targets**. The platform automates multi-echelon replenishment policies, dynamic safety stock sizing under coupled lead-time and demand variance, constrained non-linear budget optimization (SLSQP), ABC/XYZ portfolio stratification, and Monte Carlo discrete-event daily simulations.

---

## 🌟 Key Highlights & Business Capabilities

- **Stochastic Lead-Time & Demand Variance Modeling**: Implements King's combined variance convolution formula to calculate precision safety stocks and dynamic Reorder Points (ROP) across variable supplier lead times.
- **Wilson Economic Order Quantity (EOQ)**: Mathematical balance of ordering/setup costs and holding expenses with automated replenishment batch sizing and cycle time forecasting.
- **Multi-Item Working Capital Budget Optimization**: Solves constrained non-linear cost minimization programs (using SciPy's Sequential Least Squares Programming - SLSQP) under strict enterprise working capital budgets.
- **ABC-XYZ 9-Box Portfolio Stratification**: Multi-criteria portfolio classification pairing monetary turnover (ABC Pareto) with demand volatility (XYZ coefficient of variation) to automatically assign operational inventory strategies.
- **Daily Discrete-Event Monte Carlo Simulation**: 180-day digital twin simulating stochastic daily demand, lead-time variance, pipeline purchase orders, holding costs, and lost sales to compare legacy heuristic policies with optimized policies.
- **Dual Data Ingestion Pipeline**: Ingests both single-file consolidated CSV uploads and multi-table relational datasets (`sku_master.csv`, `sales_daily.csv`, `inventory_snapshots.csv`, `calendar.csv`) with automatic schema reconciliation, category normalization, and data sanitization.
- **Interactive Production Streamlit Suite**: A rich 3-page analytics suite featuring operational KPIs, 3x3 interactive heatmaps, Pareto curves, sensitivity analysis, automated purchase order generation, and policy comparison charts.

---

## 📐 Mathematical Formulations & Theoretical Framework

### 1. Economic Order Quantity (Wilson EOQ)
The Economic Order Quantity identifies the purchase order quantity $Q^*$ that minimizes the total annual inventory management cost:

$$\text{TIC}(Q) = \text{Ordering Cost} + \text{Holding Cost} = \left(\frac{D}{Q} \cdot S\right) + \left(\frac{Q}{2} \cdot H\right)$$

Taking the first derivative with respect to $Q$ and solving for $\frac{d\text{TIC}}{dQ} = 0$:

$$Q^* = \text{EOQ} = \sqrt{\frac{2 \cdot D \cdot S}{H}}$$

Where:
- $D$: Annual Demand (units/year) $= \bar{d}_{\text{daily}} \times 365$
- $S$: Fixed administrative ordering/setup cost per purchase order (\$)
- $H$: Annual holding cost per unit (\$/unit/year) $= c \times h_{\text{rate}}$
  - $c$: Unit purchasing cost (\$)
  - $h_{\text{rate}}$: Annual capital holding cost rate (typically $15\% - 30\%$)

**Derived Replenishment Metrics**:
- **Optimal Orders per Year ($N^*$)**: $N^* = \frac{D}{\text{EOQ}}$
- **Replenishment Cycle Time ($T^*$)**: $T^* = \frac{365}{N^*}$ days
- **Total Annual Optimized Cost ($\text{TIC}^*$)**: $\text{TIC}^* = \sqrt{2 \cdot D \cdot S \cdot H}$

---

### 2. Stochastic Safety Stock with Lead-Time Variability (King's Formula)
When customer demand rate ($d$) and vendor delivery lead time ($L$) are both independent stochastic random variables, the standard deviation of demand during the lead time ($\sigma_{LT}$) is computed through error propagation (Gaussian convolution):

$$\sigma_{LT} = \sqrt{\bar{L} \cdot \sigma_D^2 + \bar{D}^2 \cdot \sigma_L^2}$$

The required **Safety Stock ($\text{SS}$)** for a target Cycle Service Level (CSL) is:

$$\text{SS} = Z \cdot \sigma_{LT} = \Phi^{-1}(\text{CSL}) \cdot \sqrt{\bar{L} \cdot \sigma_D^2 + \bar{D}^2 \cdot \sigma_L^2}$$

Where:
- $\bar{D}$: Average daily demand rate
- $\sigma_D$: Daily demand standard deviation
- $\bar{L}$: Average supplier lead time (in days)
- $\sigma_L$: Standard deviation of supplier lead time (in days)
- $Z = \Phi^{-1}(\text{CSL})$: Standard normal inverse cumulative distribution function (quantile) evaluated using `scipy.stats.norm.ppf` (e.g., $90\% \rightarrow Z \approx 1.282$, $95\% \rightarrow Z \approx 1.645$, $99\% \rightarrow Z \approx 2.326$)

> **Deterministic Fallback**: In scenarios where lead time is constant ($\sigma_L = 0$), the formula simplifies to the classical model:
> $$\text{SS} = Z \cdot \sigma_D \cdot \sqrt{\bar{L}}$$

---

### 3. Dynamic Reorder Point (ROP)
The Reorder Point establishes the inventory inventory threshold that triggers an automated purchase order of size $Q^*$:

$$\text{ROP} = \mu_{LT} + \text{Safety Stock} = (\bar{D} \times \bar{L}) + \text{SS}$$

#### Inventory Health State Machine:
Operational inventory positions are classified across 5 distinct states:
1. **`CRITICAL_STOCKOUT`**: $\text{On-Hand Stock} = 0$. Immediate stockout / line shutdown risk.
2. **`BELOW_SAFETY_STOCK`**: $0 < \text{On-Hand Stock} \le \text{Safety Stock}$. Buffer stock breached.
3. **`REORDER_NOW`**: $\text{Safety Stock} < \text{Net Inventory} \le \text{ROP}$. Replenishment trigger tripped.
4. **`HEALTHY`**: $\text{ROP} < \text{Net Inventory} \le \text{ROP} + \text{EOQ}$. Stock level is nominal.
5. **`OVERSTOCKED`**: $\text{Net Inventory} > \text{ROP} + 1.5 \times \text{EOQ}$. Excess working capital tied up.

*Note: $\text{Net Inventory} = \text{On-Hand Units} + \text{On-Order Units}$.*

---

### 4. ABC-XYZ Portfolio Stratification & 9-Box Matrix
SKUs are dual-classified based on revenue impact and demand uncertainty:

#### A. ABC Value Stratification (Pareto Principle)
Calculated from **Annual Consumption Value** ($\text{ACV} = D \times c$):
- **Class A (Vital Few)**: Top $80\%$ cumulative value (typically $\approx 15-20\%$ of SKUs).
- **Class B (Moderate)**: Next $15\%$ cumulative value (typically $\approx 20-30\%$ of SKUs).
- **Class C (Trivial Many)**: Lowest $5\%$ cumulative value (typically $\approx 50-60\%$ of SKUs).

#### B. XYZ Demand Volatility Stratification
Determined by the **Coefficient of Variation ($CV_D$)**:
$$CV_D = \frac{\sigma_D}{\bar{D}}$$
- **Class X (Predictable)**: $CV_D \le 0.20$ (High forecast accuracy, stable consumption).
- **Class Y (Moderate)**: $0.20 < CV_D \le 0.50$ (Seasonal variability or campaign fluctuations).
- **Class Z (Erratic)**: $CV_D > 0.50$ (Lumpy, sporadic, or project-driven demand).

#### C. Operational Policy Matrix (9-Box)
| Matrix | Class X (Stable) | Class Y (Variable) | Class Z (Erratic) |
|---|---|---|---|
| **Class A (High Value)** | **AX**: Just-In-Time (JIT), Vendor Managed Inventory (VMI), daily replenishment. | **AY**: Continuous review, dynamic ROP with safety buffer. | **AZ**: Frequent review, strict customer allocation, contract buffers. |
| **Class B (Medium Value)** | **BX**: Automated EOQ batching, monthly review cycles. | **BY**: Periodic review, seasonal buffer adjustment. | **BZ**: Moderate safety stocks, collaborative planning. |
| **Class C (Low Value)** | **CX**: High batch sizes, simplified two-bin replenishment. | **CY**: Bulk orders, semi-annual review. | **CZ**: On-demand / Drop-shipping, minimal safety stock, order-on-request. |

---

### 5. Multi-Item Budget-Constrained Optimization
When purchasing all unconstrained EOQ batches simultaneously exceeds corporate working capital limits, the system solves a constrained non-linear program using SciPy's Sequential Least Squares Programming (SLSQP):

$$\min_{\{Q_1, \dots, Q_M\}} \sum_{i=1}^{M} \left( \frac{D_i}{Q_i} S_i + \frac{Q_i}{2} c_i h_{\text{rate}, i} \right)$$
$$\text{subject to} \quad \sum_{i=1}^{M} \frac{Q_i}{2} c_i \le B_{\text{max}}, \quad Q_i \ge 1 \quad \forall i \in \{1, \dots, M\}$$

---

## 🏛️ Architecture & System Data Flow

```mermaid
graph TD
    subgraph Data Layer
        A1[data/sample_inventory_data.csv] --> B[src/data_loader.py]
        A2[data/Retail Sales and Inventory Dataset/] --> B
        A3[User CSV Upload] --> B
    end

    subgraph Analytical Core
        B --> C1[src/inventory_analysis.py<br/>ABC & XYZ Segmentation]
        B --> C2[src/eoq.py<br/>Wilson EOQ & Batch Engine]
        B --> C3[src/safety_stock.py<br/>King's Stochastic Safety Stock]
        C2 & C3 --> C4[src/reorder_engine.py<br/>ROP & Health Classification]
        C2 & C4 --> C5[src/optimization.py<br/>SLSQP Capital Constraint Solver]
        C4 --> C6[src/simulation.py<br/>Monte Carlo Discrete-Event Engine]
    end

    subgraph UI & Presentation Layer
        C1 & C4 --> D1[app.py<br/>Executive Landing & Global KPIs]
        C1 & C4 --> D2[pages/1_Dashboard.py<br/>Operational Overview & 3x3 Heatmap]
        C1 & C2 --> D3[pages/2_Inventory_Analysis.py<br/>Pareto Curves & Sensitivity Analysis]
        C4 & C5 & C6 --> D4[pages/3_Recommendations.py<br/>PO Generation & Policy Comparison]
    end
```

---

## 📂 Repository Structure

```
inventory-optimization/
├── app.py                          # Streamlit application portal & executive overview
├── pages/
│   ├── 1_Dashboard.py              # Operational portfolio overview, 3x3 heatmap & risk table
│   ├── 2_Inventory_Analysis.py     # ABC Pareto curves, XYZ distributions & sensitivity engine
│   └── 3_Recommendations.py        # Automated PO generation, budget solver & Monte Carlo simulation
├── src/
│   ├── __init__.py                 # Public package exports and namespace definition
│   ├── data_loader.py              # Dual ingestion (Single CSV & Multi-table Kaggle dataset)
│   ├── inventory_analysis.py       # ABC Pareto, XYZ volatility & 9-box matrix stratification
│   ├── eoq.py                      # Wilson EOQ, holding/ordering cost trade-off & batch helpers
│   ├── safety_stock.py             # King's stochastic safety stock with lead-time variability
│   ├── reorder_engine.py           # Reorder Point (ROP) & 5-tier inventory health classifier
│   ├── optimization.py             # Working capital cost reduction & SLSQP budget optimizer
│   └── simulation.py               # 180-day Monte Carlo discrete-event daily inventory simulator
├── data/
│   ├── sample_inventory_data.csv   # Benchmark dataset (60 industrial SKUs across 4 sectors)
│   └── Retail Sales and Inventory Dataset/
│       ├── sku_master.csv          # Catalog attributes, base costs, list prices
│       ├── sales_daily.csv         # Multi-year transactional sales records
│       ├── inventory_snapshots.csv # On-hand, on-order, lead time history
│       └── calendar.csv            # Holidays, promotional markers, seasonal flags
├── scripts/
│   ├── generate_sample_data.py     # Script to generate reproducible synthetic benchmark datasets
│   └── verify_pipeline.py          # Automated end-to-end pipeline validation script
├── tests/
│   ├── __init__.py                 # Test module marker
│   ├── test_inventory.py           # Core functional unit & integration tests
│   ├── test_data_loader_and_analysis.py  # Data ingestion, schema validation & ABC/XYZ tests
│   └── test_optimization_algorithms.py   # Mathematical verification of EOQ, SS, ROP & SLSQP
├── Dockerfile                      # Production container spec (Python 3.11-slim & healthcheck)
├── requirements.txt                # Pinned production Python dependencies
└── README.md                       # Comprehensive technical and operational documentation
```

---

## 🛠️ Local Setup Instructions

### Prerequisites
- Python 3.11 or higher
- Git
- Virtual environment tool (`venv`)

### Step 1: Clone & Navigate to Repository
```bash
git clone https://github.com/your-username/inventory-optimization.git
cd inventory-optimization
```

### Step 2: Create & Activate Virtual Environment
```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate

# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### Step 3: Install Pinned Dependencies
```bash
pip install --upgrade pip
pip install --no-cache-dir -r requirements.txt
```

### Step 4: Run End-to-End Verification Pipeline
```bash
python scripts/verify_pipeline.py
```

### Step 5: Launch Streamlit Dashboard
```bash
streamlit run app.py
```
Open your web browser at **`http://localhost:8501`**.

---

## 🐳 Docker Build & Run Instructions

The container image is built from `python:3.11-slim` with healthcheck diagnostics configured.

### Step 1: Build the Docker Image
```bash
docker build -t inventory-optimization:latest .
```

### Step 2: Run the Docker Container
```bash
docker run -d \
  --name inventory-app \
  -p 8501:8501 \
  --restart unless-stopped \
  inventory-optimization:latest
```

### Step 3: Verify Container Health
```bash
docker ps --filter "name=inventory-app"
```
The status will display `healthy` once Streamlit responds to the internal `_stcore/health` probe.

### Step 4: Access Application
Navigate to `http://localhost:8501` in your browser.

### Step 5: Stop and Clean Up
```bash
docker stop inventory-app
docker rm inventory-app
```

---

## 🧪 Test Execution Suite

The test suite covers algorithmic formulations, boundary conditions, edge cases (zero demand, negative values), schema enforcement, and Monte Carlo discrete-event dynamics.

### Run All Test Suites
```bash
pytest -v
```

### Run Specific Test Modules
```bash
# Core supply chain algorithm suite
pytest tests/test_inventory.py -v

# Data ingestion, schema validation, and ABC-XYZ tests
pytest tests/test_data_loader_and_analysis.py -v

# Mathematical verification of EOQ, King's formula, and SLSQP solver
pytest tests/test_optimization_algorithms.py -v
```

### Expected Output
```text
============================== 55 passed in 0.80s ==============================
```

---

## 🖼️ User Interface Walkthrough & Operational Metric Definitions

### 1. Executive Operations Portal (`app.py`)
- **Visual**: Global KPI metric ribbon, architecture diagram, and data ingestion portal.
- **Operational Metrics**:
  - `Total Monitored SKUs`: Active product catalog items under optimization.
  - `Inventory Valuation ($)`: Total capital tied up in physical on-hand warehouse inventory:
    $$\sum_{i=1}^N \text{current\_stock}_i \times \text{unit\_cost}_i$$
  - `Critical Stockout Alerts`: Count of SKUs with zero physical stock on hand.
  - `Projected Annual Cost Savings ($)`: Expected dollar savings achieved by shifting from legacy ordering heuristics to Wilson EOQ:
    $$\text{Savings} = \text{TIC}_{\text{legacy}} - \text{TIC}_{\text{EOQ}}$$

---

### 2. Operational Overview & Portfolio Health (`pages/1_Dashboard.py`)
- **Visual**: ABC-XYZ 3x3 distribution heatmap, inventory status donut chart, and prioritized "Action Required" dispatch queue.
- **Operational Metrics**:
  - `ABC-XYZ 9-Box Distribution`: Dual segmentation of item counts and monetary valuation across the 9 risk quadrants.
  - `Inventory Health Breakdown`: Percentage share of catalog across 5 health states (`CRITICAL_STOCKOUT`, `BELOW_SAFETY_STOCK`, `REORDER_NOW`, `HEALTHY`, `OVERSTOCKED`).
  - `Reorder Urgency Table`: Priority table of items requiring immediate purchase order authorization with stock deficit indicators.

---

### 3. Inventory Analysis & Sensitivity Exploration (`pages/2_Inventory_Analysis.py`)
- **Visual**: Interactive ABC Pareto cumulative value curve, XYZ demand volatility distributions, and dynamic sensitivity sliders.
- **Operational Metrics**:
  - `Cumulative Value Share (%)`: Cumulative percentage of annual monetary consumption plotted against rank order.
  - `Coefficient of Variation ($CV_D$)`: Relative dispersion metric measuring demand predictability ($\sigma_D / \bar{D}$).
  - `Sensitivity Trade-Off`: Interactive simulation of holding cost rate adjustments ($\pm 50\%$) and ordering cost fluctuations on optimal batch sizes.

---

### 4. Recommendations, SLSQP Solver & Digital Twin (`pages/3_Recommendations.py`)
- **Visual**: Purchase Order generation grid, SLSQP budget constraint solver, and 180-day Monte Carlo inventory trajectory digital twin.
- **Operational Metrics**:
  - `Recommended Order Qty ($Q^*$)`: Optimal replenishment quantity based on EOQ or SLSQP budget constraints.
  - `Net Replenishment Investment ($)`: Capital expenditure required to execute all pending purchase orders:
    $$\sum_{i \in \text{Reorder}} Q_i^* \times \text{unit\_cost}_i$$
  - `Cycle Service Level (CSL)`: Targeted probability of non-stockout during supplier lead time ($\Phi(Z)$).
  - `Fill Rate (%)`: Proportion of customer demand satisfied directly from on-hand inventory over the simulation horizon:
    $$\text{Fill Rate} = 1 - \frac{\sum \text{Lost Sales}}{\sum \text{Total Customer Demand}}$$
  - `Lost Sales (Units)`: Cumulative unmet consumer demand during stockout periods.

---

## 📄 License
This project is open-source software licensed under the **MIT License**.

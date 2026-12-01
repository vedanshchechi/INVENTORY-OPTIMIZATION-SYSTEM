#!/usr/bin/env python3
"""
Script to generate a comprehensive, professional PDF guide:
"Beginner's Guide to Inventory Optimization & Supply Chain Intelligence in AI/ML"
"""

import os
import sys
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether, HRFlowable
)
from reportlab.pdfgen import canvas

# Color Palette
PRIMARY = colors.HexColor("#1E3A8A")       # Deep Navy
SECONDARY = colors.HexColor("#0284C7")     # Sky Blue
ACCENT = colors.HexColor("#0D9488")        # Teal
DARK_TEXT = colors.HexColor("#0F172A")     # Slate 900
BODY_TEXT = colors.HexColor("#334155")     # Slate 700
LIGHT_BG = colors.HexColor("#F8FAFC")      # Slate 50
CARD_BG = colors.HexColor("#F1F5F9")       # Slate 100
BORDER_COLOR = colors.HexColor("#CBD5E1")  # Slate 300
HIGHLIGHT = colors.HexColor("#EA580C")     # Amber / Orange
SUCCESS = colors.HexColor("#16A34A")       # Green

class NumberedCanvas(canvas.Canvas):
    """Custom canvas that computes total page count and adds running headers/footers."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_header_footer(num_pages)
            super().showPage()
        super().save()

    def draw_header_footer(self, page_count):
        if self._pageNumber == 1:
            return  # Skip header/footer on title/cover page

        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#64748B"))

        # Running Header
        self.drawString(54, letter[1] - 36, "📦 Inventory Optimization & Supply Chain Intelligence — Beginner's Guide")
        self.setStrokeColor(BORDER_COLOR)
        self.setLineWidth(0.5)
        self.line(54, letter[1] - 42, letter[0] - 54, letter[1] - 42)

        # Running Footer
        page_str = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(letter[0] - 54, 32, page_str)
        self.drawString(54, 32, "Demand Forecasting Project 2 • Educational & Reference Guide")
        self.line(54, 44, letter[0] - 54, 44)

        self.restoreState()


def create_callout(text, title="KEY CONCEPT", bg_color=CARD_BG, border_color=PRIMARY):
    """Creates a beautifully styled callout box."""
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'CalloutTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=10,
        leading=13,
        textColor=border_color,
        spaceAfter=4
    )
    body_style = ParagraphStyle(
        'CalloutBody',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        leading=13,
        textColor=DARK_TEXT
    )
    content = [
        Paragraph(title, title_style),
        Paragraph(text, body_style)
    ]
    t = Table([[content]], colWidths=[letter[0] - 108])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), bg_color),
        ('BOX', (0, 0), (-1, -1), 1, border_color),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('LEFTPADDING', (0, 0), (-1, -1), 12),
        ('RIGHTPADDING', (0, 0), (-1, -1), 12),
    ]))
    return t


def create_code_block(code_text):
    """Creates a formatted code snippet box."""
    styles = getSampleStyleSheet()
    code_style = ParagraphStyle(
        'CodeStyle',
        parent=styles['Normal'],
        fontName='Courier',
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#0F172A")
    )
    # preserve line breaks by replacing \n with <br/> and spaces with &nbsp;
    formatted = code_text.strip().replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
    formatted = formatted.replace('\n', '<br/>').replace(' ', '&nbsp;')
    p = Paragraph(formatted, code_style)
    t = Table([[p]], colWidths=[letter[0] - 108])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
        ('BOX', (0, 0), (-1, -1), 0.75, colors.HexColor("#CBD5E1")),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('LEFTPADDING', (0, 0), (-1, -1), 10),
        ('RIGHTPADDING', (0, 0), (-1, -1), 10),
    ]))
    return t


def build_pdf(filename="Inventory_Optimization_Beginner_Guide.pdf"):
    doc = SimpleDocTemplate(
        filename,
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54
    )

    styles = getSampleStyleSheet()
    
    # Custom Paragraph Styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=22,
        leading=26,
        textColor=PRIMARY,
        alignment=1, # Center
        spaceAfter=6
    )

    subtitle_style = ParagraphStyle(
        'DocSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=12,
        leading=16,
        textColor=SECONDARY,
        alignment=1, # Center
        spaceAfter=10
    )

    meta_style = ParagraphStyle(
        'DocMeta',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#64748B"),
        alignment=1,
        spaceAfter=15
    )

    h1_style = ParagraphStyle(
        'Heading1_Custom',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=14,
        leading=18,
        textColor=PRIMARY,
        spaceBefore=12,
        spaceAfter=6,
        keepWithNext=True
    )

    h2_style = ParagraphStyle(
        'Heading2_Custom',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=11,
        leading=14,
        textColor=SECONDARY,
        spaceBefore=9,
        spaceAfter=4,
        keepWithNext=True
    )

    body_style = ParagraphStyle(
        'Body_Custom',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        leading=13.5,
        textColor=BODY_TEXT,
        spaceAfter=5
    )

    bullet_style = ParagraphStyle(
        'Bullet_Custom',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8.5,
        leading=12.5,
        textColor=BODY_TEXT,
        leftIndent=12,
        spaceAfter=3
    )

    table_cell = ParagraphStyle(
        'TableCell',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8,
        leading=11,
        textColor=DARK_TEXT
    )

    table_header = ParagraphStyle(
        'TableHeader',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8,
        leading=11,
        textColor=colors.white
    )

    story = []

    # =========================================================================
    # PAGE 1: TITLE & BUSINESS FOUNDATION
    # =========================================================================
    story.append(Paragraph("INVENTORY OPTIMIZATION &amp; SUPPLY CHAIN INTELLIGENCE", title_style))
    story.append(Paragraph("A Complete Beginner's Guide: From Statistical Principles to Production Systems", subtitle_style))
    story.append(Paragraph("Target Project: <code>inventory-optimization</code> &nbsp;|&nbsp; Demand Forecasting Project 2 &nbsp;|&nbsp; AI / Machine Learning Foundations", meta_style))
    story.append(HRFlowable(width="100%", thickness=1.5, color=PRIMARY, spaceBefore=0, spaceAfter=12))

    overview_text = (
        "<b>Welcome to Inventory Optimization!</b> In real-world data science, making an accurate forecast "
        "is only half the battle. Once you know <i>what demand to expect</i>, an enterprise must decide: "
        "<b>When to reorder?</b>, <b>How much to order?</b>, and <b>How much buffer stock to keep?</b> "
        "This project bridges the gap between predictive demand modeling and prescriptive supply chain operations, "
        "balancing working capital, ordering costs, and customer service level targets."
    )
    story.append(create_callout(overview_text, "EXECUTIVE SUMMARY", CARD_BG, PRIMARY))
    story.append(Spacer(1, 10))

    story.append(Paragraph("1. The Fundamental Problem: The Retailer's Dilemma", h1_style))
    story.append(Paragraph(
        "Every retail or manufacturing enterprise (Amazon, Walmart, Tesla, Target) manages thousands of products "
        "(known as <b>SKUs</b> — Stock Keeping Units). Every single SKU forces business managers to balance three conflicting forces:",
        body_style
    ))

    story.append(Paragraph("• <b>Cost of Having Too Much Stock (Holding Cost):</b> Warehousing rent, climate control, insurance, capital interest, product obsolescence, damage, and depreciation.", bullet_style))
    story.append(Paragraph("• <b>Cost of Having Too Little Stock (Stockout Cost):</b> Lost immediate revenue, expensive emergency rush air-freight, customer churn, and long-term brand damage.", bullet_style))
    story.append(Paragraph("• <b>Cost of Ordering in Tiny Batches (Ordering Cost):</b> Supplier order-processing fees, shipping logistics, customs documentation, and receiving warehouse dock inspections.", bullet_style))

    story.append(Spacer(1, 6))
    story.append(Paragraph("Where Inventory Optimization Fits in Machine Learning", h2_style))
    story.append(Paragraph(
        "In modern enterprise AI systems, inventory optimization represents the <b>decision layer</b> of a two-stage pipeline:",
        body_style
    ))
    
    pipeline_text = (
        "<b>Stage 1: Predictive AI (Demand Forecasting)</b><br/>"
        "Machine learning models (XGBoost, LightGBM, Prophet, LSTM) analyze historical daily sales, "
        "promotions, seasonality, holidays, and pricing trends to forecast <b>Expected Daily Demand (D)</b> "
        "and its uncertainty (Standard Deviation σ<sub>D</sub>).<br/><br/>"
        "<b>Stage 2: Prescriptive AI (Inventory Optimization Engine — This Project)</b><br/>"
        "Takes the forecasts and standard deviations as inputs, balances holding vs. ordering costs, "
        "and solves for the exact <b>Economic Order Quantity (EOQ)</b>, <b>Safety Stock (SS)</b>, and "
        "<b>Reorder Point (ROP)</b> for every SKU."
    )
    story.append(create_callout(pipeline_text, "AI/ML SYSTEM PIPELINE: PREDICTION TO DECISION", LIGHT_BG, SECONDARY))
    story.append(PageBreak())

    # =========================================================================
    # PAGE 2: MATHEMATICAL FOUNDATIONS (EOQ, SAFETY STOCK, ROP)
    # =========================================================================
    story.append(Paragraph("2. Mathematical Foundations &amp; Formulations", h1_style))
    story.append(Paragraph(
        "The analytical core of this repository implements three core mathematical models to determine replenishment rules:",
        body_style
    ))

    # 2.1 EOQ
    story.append(Paragraph("A. Wilson Economic Order Quantity (EOQ)", h2_style))
    story.append(Paragraph(
        "The Wilson EOQ formula identifies the replenishment order size <b>Q*</b> that minimizes total annual inventory costs (TIC):",
        body_style
    ))
    
    eoq_box = (
        "<b>Total Annual Cost Curve TIC(Q):</b> TIC = (D / Q) × S + (Q / 2) × H<br/>"
        "<b>Optimal Order Quantity:</b> Q* = √[ (2 × D × S) / H ]<br/>"
        "• <b>D:</b> Annual Demand (units/year = avg daily demand × 365)<br/>"
        "• <b>S:</b> Fixed ordering/setup cost per purchase order ($)<br/>"
        "• <b>H:</b> Holding cost per unit per year ($) = Unit Cost × Annual Holding Rate (typically 15% - 30%)<br/>"
        "• <b>Optimal Orders / Year:</b> N* = D / EOQ &nbsp;|&nbsp; <b>Cycle Time Between Orders:</b> T* = 365 / N* days<br/>"
        "• <b>Key Insight:</b> At EOQ, Annual Ordering Cost exactly equals Annual Holding Cost!"
    )
    story.append(create_callout(eoq_box, "MODEL 1: WILSON EOQ FORMULA (src/eoq.py)", LIGHT_BG, SECONDARY))
    story.append(Spacer(1, 8))

    # 2.2 Safety Stock & King's Formula
    story.append(Paragraph("B. Stochastic Safety Stock &amp; King's Formula", h2_style))
    story.append(Paragraph(
        "In the real world, daily customer demand fluctuates (demand variance σ<sub>D</sub>), and suppliers rarely deliver on an exact timetable "
        "(lead-time variance σ<sub>L</sub>). To buffer against both uncertainties simultaneously, the engine uses <b>King's Formula</b> (Gaussian convolution):",
        body_style
    ))

    ss_box = (
        "<b>Lead Time Standard Deviation:</b> σ<sub>LT</sub> = √[ L × σ<sub>D</sub><sup>2</sup> + D<sup>2</sup> × σ<sub>L</sub><sup>2</sup> ]<br/>"
        "<b>Safety Stock Buffer (SS):</b> SS = Z × σ<sub>LT</sub><br/>"
        "• <b>L:</b> Average Supplier Delivery Lead Time (in days)<br/>"
        "• <b>D:</b> Average Daily Customer Demand (units/day)<br/>"
        "• <b>Z (Z-Score):</b> Quantile from the Standard Normal Distribution corresponding to the target Cycle Service Level (CSL):<br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;90% CSL ➔ Z = 1.282 &nbsp;|&nbsp; 95% CSL ➔ Z = 1.645 &nbsp;|&nbsp; 99% CSL ➔ Z = 2.326<br/>"
        "• <b>Deterministic Fallback:</b> If vendor lead time is fixed (σ<sub>L</sub> = 0), SS simplifies to: Z × σ<sub>D</sub> × √L."
    )
    story.append(create_callout(ss_box, "MODEL 2: KING'S STOCHASTIC SAFETY STOCK (src/safety_stock.py)", LIGHT_BG, SECONDARY))
    story.append(Spacer(1, 8))

    # 2.3 Reorder Point
    story.append(Paragraph("C. Dynamic Reorder Point (ROP) &amp; Health State Machine", h2_style))
    story.append(Paragraph(
        "The <b>Reorder Point (ROP)</b> establishes the exact inventory threshold that triggers an automated purchase order of size EOQ:",
        body_style
    ))
    rop_box = (
        "<b>Reorder Point:</b> ROP = (Average Daily Demand × Average Lead Time) + Safety Stock<br/>"
        "<b>5-Tier Health Classification State Machine (src/reorder_engine.py):</b><br/>"
        "1. <b>CRITICAL_STOCKOUT:</b> Current Stock = 0 (Immediate stockout, lost sales occurring)<br/>"
        "2. <b>BELOW_SAFETY_STOCK:</b> 0 &lt; Current Stock ≤ Safety Stock (Emergency replenishment window)<br/>"
        "3. <b>REORDER_NOW:</b> Net Inventory ≤ ROP (Replenishment order should be placed immediately)<br/>"
        "4. <b>HEALTHY:</b> ROP &lt; Net Inventory ≤ ROP + EOQ (Optimal operating inventory position)<br/>"
        "5. <b>OVERSTOCKED:</b> Net Inventory &gt; ROP + 1.5 × EOQ (Excess working capital trapped in warehouse)"
    )
    story.append(create_callout(rop_box, "MODEL 3: REORDER POINT &amp; HEALTH ENGINE (src/reorder_engine.py)", LIGHT_BG, ACCENT))
    story.append(PageBreak())

    # =========================================================================
    # PAGE 3: PORTFOLIO STRATIFICATION (ABC-XYZ) & OPTIMIZATION
    # =========================================================================
    story.append(Paragraph("3. ABC-XYZ Portfolio Stratification (9-Box Matrix)", h1_style))
    story.append(Paragraph(
        "In a catalog with hundreds of items, treating every item with the same replenishment policy is inefficient. "
        "The engine applies dual segmentation across monetary value (ABC) and demand predictability (XYZ):",
        body_style
    ))

    story.append(Paragraph("• <b>ABC Value Stratification (Pareto 80/20 Rule):</b> Based on Annual Consumption Value (ACV = Demand × Cost). "
                           "Class A represents the top 70-80% of annual value; Class B represents the next 15%; Class C represents the final 5-10%.", bullet_style))
    story.append(Paragraph("• <b>XYZ Demand Volatility Stratification:</b> Based on the Coefficient of Variation (CV = σ<sub>D</sub> / D). "
                           "Class X (CV ≤ 0.20) is highly predictable; Class Y (0.20 &lt; CV ≤ 0.50) is moderately volatile; Class Z (CV &gt; 0.50) is erratic.", bullet_style))
    story.append(Spacer(1, 4))

    # Table of 9 Box Matrix
    matrix_data = [
        [Paragraph("<b>Category</b>", table_header), 
         Paragraph("<b>Class X (Stable, CV ≤ 0.20)</b>", table_header), 
         Paragraph("<b>Class Y (Variable, 0.20 &lt; CV ≤ 0.50)</b>", table_header), 
         Paragraph("<b>Class Z (Erratic, CV &gt; 0.50)</b>", table_header)],
        
        [Paragraph("<b>Class A</b><br/>(Top 70-80% Value)", table_cell),
         Paragraph("<b>AX:</b> Just-In-Time (JIT), automated reorders, minimal safety stock.", table_cell),
         Paragraph("<b>AY:</b> Continuous review, dynamic safety stock, forecast-driven.", table_cell),
         Paragraph("<b>AZ:</b> Strict attention, contract buffers, collaborative planning.", table_cell)],

        [Paragraph("<b>Class B</b><br/>(Next 15% Value)", table_cell),
         Paragraph("<b>BX:</b> Automated EOQ batching, standard monthly review.", table_cell),
         Paragraph("<b>BY:</b> Periodic review, seasonal buffers, medium safety stock.", table_cell),
         Paragraph("<b>BZ:</b> Make-to-order buffers, vendor consignment stock.", table_cell)],

        [Paragraph("<b>Class C</b><br/>(Bottom 5-10% Value)", table_cell),
         Paragraph("<b>CX:</b> Bulk purchasing, large batch sizes, two-bin replenishment.", table_cell),
         Paragraph("<b>CY:</b> Periodic bulk ordering, semi-annual review cycles.", table_cell),
         Paragraph("<b>CZ:</b> On-demand / Drop-shipping, minimal safety stock, order-on-request.", table_cell)]
    ]

    col_widths = [105, 130, 130, 139]
    matrix_table = Table(matrix_data, colWidths=col_widths, repeatRows=1)
    matrix_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), PRIMARY),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('GRID', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, CARD_BG]),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ('LEFTPADDING', (0, 0), (-1, -1), 6),
        ('RIGHTPADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(matrix_table)
    story.append(Spacer(1, 10))

    # Constrained Optimization & Monte Carlo
    story.append(Paragraph("4. Budget-Constrained Optimization &amp; Simulation", h1_style))
    story.append(Paragraph("A. Working Capital Budget Optimization (SLSQP in src/optimization.py)", h2_style))
    story.append(Paragraph(
        "If purchasing unconstrained EOQs for all products exceeds the company's working capital limit ($B<sub>max</sub>$), "
        "the system solves a constrained non-linear optimization program using SciPy's Sequential Least Squares Programming (SLSQP):",
        body_style
    ))
    slsqp_code = (
        "# Objective: Minimize total annual holding and ordering costs across all M items\n"
        "minimize:    sum( (D_i / Q_i) * S_i + (Q_i / 2) * c_i * h_rate_i )\n"
        "# Constraint: Total working capital invested in cycle stock must not exceed budget\n"
        "subject to:  sum( (Q_i / 2) * c_i ) <= Budget_Max\n"
        "bounds:      Q_i >= 1 for all items i in {1, ..., M}"
    )
    story.append(create_code_block(slsqp_code))
    story.append(Spacer(1, 6))

    story.append(Paragraph("B. Monte Carlo Daily Simulation Engine (src/simulation.py)", h2_style))
    story.append(Paragraph(
        "To test policies before deploying them in production, a 180-day discrete-event simulation models stochastic retail operations: "
        "each day draws random customer demand from N(μ<sub>D</sub>, σ<sub>D</sub>), tracks supplier delivery delays, inventory levels, "
        "stockouts, holding costs, and lost sales. It outputs comparative metrics: <b>Fill Rate %</b>, <b>Stockout Days</b>, and <b>Total Cost</b>.",
        body_style
    ))
    story.append(PageBreak())

    # =========================================================================
    # PAGE 4: PROJECT ARCHITECTURE & CODE TOUR
    # =========================================================================
    story.append(Paragraph("5. Project Architecture &amp; File Tour", h1_style))
    story.append(Paragraph(
        "The codebase is cleanly separated into data ingestion, mathematical core modules, user interface, and automated unit tests:",
        body_style
    ))

    file_table_data = [
        [Paragraph("<b>File Path</b>", table_header),
         Paragraph("<b>Module Name</b>", table_header),
         Paragraph("<b>Core Responsibility &amp; Functions</b>", table_header)],

        [Paragraph("<code>src/data_loader.py</code>", table_cell),
         Paragraph("Data Ingestion", table_cell),
         Paragraph("Dual loader: ingests consolidated CSVs or Kaggle multi-table relational schema. Validates non-negativity and bounds.", table_cell)],

        [Paragraph("<code>src/inventory_analysis.py</code>", table_cell),
         Paragraph("Portfolio Stratification", table_cell),
         Paragraph("Calculates cumulative Pareto percentages for ABC classes and coefficients of variation for XYZ classes; outputs 9-box strategies.", table_cell)],

        [Paragraph("<code>src/eoq.py</code>", table_cell),
         Paragraph("Wilson EOQ Engine", table_cell),
         Paragraph("Calculates optimal batch order size (Q*), order frequencies, holding vs. ordering cost trade-offs, and batch evaluation.", table_cell)],

        [Paragraph("<code>src/safety_stock.py</code>", table_cell),
         Paragraph("Safety Stock Engine", table_cell),
         Paragraph("Computes buffer stock using King's formula and <code>scipy.stats.norm.ppf</code> for target cycle service levels (CSL).", table_cell)],

        [Paragraph("<code>src/reorder_engine.py</code>", table_cell),
         Paragraph("Reorder Point &amp; Health", table_cell),
         Paragraph("Computes ROP thresholds and evaluates current positions into 5 health states (CRITICAL_STOCKOUT to OVERSTOCKED).", table_cell)],

        [Paragraph("<code>src/optimization.py</code>", table_cell),
         Paragraph("Capital Optimizer", table_cell),
         Paragraph("Evaluates baseline vs. EOQ cost savings; executes SciPy SLSQP non-linear solver under total budget limits.", table_cell)],

        [Paragraph("<code>src/simulation.py</code>", table_cell),
         Paragraph("Monte Carlo Digital Twin", table_cell),
         Paragraph("Simulates 180 days of daily stochastic demand, pipeline replenishment orders, stockout events, and holding costs.", table_cell)],

        [Paragraph("<code>app.py</code> &amp; <code>pages/</code>", table_cell),
         Paragraph("Streamlit Dashboard", table_cell),
         Paragraph("3-page interactive analytical UI: Executive KPIs, 3x3 Heatmaps, Pareto curves, Sensitivity plots, and PO generator.", table_cell)],

        [Paragraph("<code>tests/</code>", table_cell),
         Paragraph("Automated Tests", table_cell),
         Paragraph("50+ pytest test cases verifying analytical accuracy, zero-handling, negative checks, and numerical stability.", table_cell)]
    ]

    file_table = Table(file_table_data, colWidths=[120, 95, 289], repeatRows=1)
    file_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), PRIMARY),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('GRID', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, CARD_BG]),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('LEFTPADDING', (0, 0), (-1, -1), 6),
        ('RIGHTPADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(file_table)
    story.append(Spacer(1, 12))

    story.append(Paragraph("System Data Flow", h2_style))
    flow_text = (
        "<b>1. Data Ingestion:</b> <code>data/sample_inventory_data.csv</code> or custom upload loaded via <code>load_inventory_data()</code>.<br/>"
        "<b>2. Stratification:</b> <code>perform_abc_analysis()</code> &amp; <code>perform_xyz_analysis()</code> classify every SKU.<br/>"
        "<b>3. Sizing &amp; Buffers:</b> <code>calculate_eoq()</code> and <code>calculate_safety_stock()</code> set batch size and buffer.<br/>"
        "<b>4. Replenishment Evaluation:</b> <code>ReorderRecommendationEngine</code> checks current inventory against ROP and generates POs.<br/>"
        "<b>5. UI Visualization:</b> Streamlit renders KPIs, interactive Plotly charts, and sensitivity sliders."
    )
    story.append(create_callout(flow_text, "DATA PROCESSING FLOW", LIGHT_BG, PRIMARY))
    story.append(PageBreak())

    # =========================================================================
    # PAGE 5: QUICKSTART, GLOSSARY & NEXT STEPS
    # =========================================================================
    story.append(Paragraph("6. Step-by-Step Hands-On Quickstart", h1_style))
    story.append(Paragraph(
        "Run these commands in your macOS/Linux terminal to test the code and view the live dashboard:",
        body_style
    ))

    cmd_box = (
        "# Step 1: Open Terminal and navigate to the project directory\n"
        "cd \"Demand Forecasting Project 2/inventory-optimization\"\n\n"
        "# Step 2: Activate the existing Python virtual environment\n"
        "source .venv/bin/activate\n\n"
        "# Step 3: Run the full automated verification pipeline\n"
        "python scripts/verify_pipeline.py\n\n"
        "# Step 4: Run unit tests to verify mathematical correctness\n"
        "pytest\n\n"
        "# Step 5: Launch the interactive Streamlit analytics suite\n"
        "streamlit run app.py"
    )
    story.append(create_code_block(cmd_box))
    story.append(Spacer(1, 10))

    story.append(Paragraph("7. Essential Supply Chain &amp; AIML Glossary", h1_style))
    
    glossary_data = [
        [Paragraph("<b>Term</b>", table_header), Paragraph("<b>Definition in Plain English</b>", table_header)],
        [Paragraph("<b>SKU</b>", table_cell), Paragraph("Stock Keeping Unit — a unique identifier assigned to distinct products.", table_cell)],
        [Paragraph("<b>Lead Time (L)</b>", table_cell), Paragraph("The time delay (in days) between placing a purchase order and receiving physical stock.", table_cell)],
        [Paragraph("<b>Cycle Service Level (CSL)</b>", table_cell), Paragraph("The probability that inventory will not run out during supplier replenishment lead time (e.g., 95%).", table_cell)],
        [Paragraph("<b>Fill Rate</b>", table_cell), Paragraph("The percentage of total customer demand fulfilled directly from existing on-hand stock.", table_cell)],
        [Paragraph("<b>Working Capital</b>", table_cell), Paragraph("The cash tied up in purchasing and holding unsold physical goods in the warehouse.", table_cell)],
        [Paragraph("<b>Z-Score</b>", table_cell), Paragraph("Statistical multiplier from the Gaussian (normal) distribution dictating risk protection level.", table_cell)],
        [Paragraph("<b>Monte Carlo</b>", table_cell), Paragraph("A computational method using repeated random sampling to simulate stochastic real-world systems.", table_cell)],
        [Paragraph("<b>SLSQP</b>", table_cell), Paragraph("Sequential Least Squares Programming: a numerical algorithm for solving constrained non-linear optimization problems.", table_cell)]
    ]

    glossary_table = Table(glossary_data, colWidths=[120, 384], repeatRows=1)
    glossary_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), SECONDARY),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('GRID', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, CARD_BG]),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('LEFTPADDING', (0, 0), (-1, -1), 6),
        ('RIGHTPADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(glossary_table)
    story.append(Spacer(1, 10))

    footer_note = (
        "<b>Your Learning Roadmap in AIML:</b><br/>"
        "1. <b>Explore the Tests:</b> Open <code>tests/test_optimization_algorithms.py</code> to see how simple numeric values yield exact EOQ and Safety Stock answers.<br/>"
        "2. <b>Explore the Math:</b> Check <code>src/safety_stock.py</code> to see how <code>scipy.stats.norm.ppf</code> turns confidence percentages into Z-scores.<br/>"
        "3. <b>Connect to ML:</b> Notice how the outputs of demand forecasting models (predicted mean demand and standard deviation) become the direct inputs to this optimization engine!"
    )
    story.append(create_callout(footer_note, "WHERE TO GO FROM HERE", LIGHT_BG, PRIMARY))

    # Build document
    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"PDF successfully built: {filename}")



if __name__ == "__main__":
    output_pdf = sys.argv[1] if len(sys.argv) > 1 else "Inventory_Optimization_Beginner_Guide.pdf"
    build_pdf(output_pdf)

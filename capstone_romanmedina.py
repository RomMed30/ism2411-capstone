# ISM2411 Capstone — Accounts Payable Ledger Analysis
# Author: Roman Medina
# Date:   12/6/26

# Business Questions:
#   1. Which vendors and payment terms get paid late most often?
#   2. Which departments spend the most, and on what?
#   3. Does spending jump at the start or end of the year?
#   4. How much money was put at risk by invoices entered twice, and with which vendors?

# AI Disclosure:I was assisted by Claude code to help get me start writing and debugging the cleaning and chart code, finishing the majority on my own, and help to draft the report on the code

import os

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

# Consistent, readable chart style for every figure
sns.set_theme(style="whitegrid", context="talk", font_scale=0.8)
BLUE, ORANGE, AQUA, YELLOW, GRAY = "#257de0", "#f47230", "#00b894", "#f2a600", "#9c9c9c"
os.makedirs("charts", exist_ok=True)


def dollars(x, _pos=None):
    """Axis formatter: 1500000 -> $1.5M, 25000 -> $25K."""
    if abs(x) >= 1_000_000:
        return f"${x / 1_000_000:.1f}M"
    if abs(x) >= 1_000:
        return f"${x / 1_000:.0f}K"
    return f"${x:.0f}"


# ── 1. LOAD ───────────────────────────────────────────────────
DATA_FILE = "data/capstone_accounting.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

# Data quality issues observed on first inspection (M13):
#  - Column names have spaces and capitals ("Invoice Date")
#  - invoice_date: 29 blanks, junk text (TBD, pending, unknown, 00/00/0000),
#    impossible dates (2025-13-01, 2025-02-30), and some typed as
#    "03/14/2025" or "February 4 2025"
#  - amount stored as text with "$" and ","; credit memos written "-$45.00"
#  - expense_category: mixed capitals, extra spaces, and two misspellings
#    ("office suplies", "Sofware")
#  - department: 103 blanks
#  - days_to_pay: 96 blanks, and 3 rows of 9999 (a placeholder, not real)
#  - 40 exact duplicate rows (the same invoice entered twice)

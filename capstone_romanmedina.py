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


# ── 2. CLEAN ──────────────────────────────────────────────────
# Document every decision with a comment explaining WHY.

# Standardize column names so they are easy to type: "Invoice Date" -> invoice_date
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Fix amount: strip "$" and ",", convert to float.
# Reason: money must be numeric before we can add it up. The minus sign is kept.
df["amount"] = df["amount"].str.replace("$", "", regex=False)
df["amount"] = df["amount"].str.replace(",", "", regex=False).astype(float)

# Measure duplicate invoices BEFORE removing them.
# Reason: in accounts payable a duplicate row is an invoice entered twice,
# so it is a finding (possible double payment), not just noise. Saved for Q4.
duplicate_rows = df[df.duplicated()].copy()
print(f"\nDuplicate invoices: {len(duplicate_rows)} "
      f"worth ${duplicate_rows['amount'].sum():,.2f}")

# Remove duplicates so each invoice is counted once in every other analysis
df = df.drop_duplicates()

# Parse invoice_date. format="mixed" reads the "03/14/2025" and
# "February 4 2025" styles; junk and impossible dates become NaT.
df["invoice_date"] = pd.to_datetime(df["invoice_date"], format="mixed", errors="coerce")

# Drop rows with no usable date (42 rows, under 1%).
# Reason: Q3 needs a month for every invoice, and guessing a date would
# put real money in the wrong month.
df = df.dropna(subset=["invoice_date"])

# days_to_pay of 9999 is a placeholder someone typed, not a real payment time.
# Reason: set to missing instead of deleting the row, so the invoice still
# counts toward spending but not toward late-payment rates.
df.loc[df["days_to_pay"] == 9999, "days_to_pay"] = pd.NA

# Leave the other missing days_to_pay blank (do NOT fill with the median).
# Reason: filling would invent whether an invoice was paid late or on time.
# These rows are simply left out of the Q1 late-payment rate.

# Fill missing department with "Unassigned".
# Reason: the money was still spent; dropping it would understate total spend.
df["department"] = df["department"].fillna("Unassigned")

# Fix category typos: case and spaces first, then the two misspellings
# that value_counts() shows
df["expense_category"] = df["expense_category"].str.strip().str.title()
print(df["expense_category"].value_counts())
df["expense_category"] = df["expense_category"].replace(
    {"Office Suplies": "Office Supplies", "Sofware": "Software"}
)

# Credit memos (negative amounts) are KEPT.
# Reason: a credit memo means the vendor owes us, so it lowers net spending.
# They are excluded only from Q1, because "paying late" doesn't apply to them.
print("Credit memos kept:", (df["amount"] < 0).sum())
print("Clean shape:", df.shape)

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
df["month"] = df["invoice_date"].dt.month
df["quarter"] = df["invoice_date"].dt.quarter
# "Net 30" -> 30: the number of days we are allowed to take to pay
df["terms_days"] = df["payment_terms"].str.extract(r"(\d+)", expand=False).astype(int)
df["is_late"] = df["days_to_pay"] > df["terms_days"]
df["days_late"] = df["days_to_pay"] - df["terms_days"]

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())
total_spend = df["amount"].sum()
print(f"\nTotal net spend: ${total_spend:,.2f}")
print("\nSpend by department:")
print(df.groupby("department")["amount"].sum().sort_values(ascending=False))


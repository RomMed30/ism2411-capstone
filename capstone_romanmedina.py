# ISM2411 Capstone — Accounts Payable Ledger Analysis
# Author: Roman Medina
# Date:   12/6/26

# Business Questions:
#   1. Which vendors and payment terms get paid late most often?
#   2. Which departments spend the most, and on what?
#   3. Does spending jump at the start or end of the year?
#   4. How much money was put at risk by invoices entered twice, and with which vendors?

# AI Disclosure:I used Claude (AI assistant) for Python to generate starter code for loading, cleaning, and charts, which I reviewed and modified to fit my analysis. I chose the business questions, made every cleaning decision, chose the chart types, and wrote all interpretations, the report, and the video myself.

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


# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Which vendors and payment terms get paid late most often?
# Late = days_to_pay is more than the terms allow. Only real invoices
# (amount > 0) with a known days_to_pay are included.
payments = df[(df["amount"] > 0) & df["days_to_pay"].notna()]

overall_late_rate = payments["is_late"].mean()
late_by_terms = payments.groupby("payment_terms").agg(
    invoices=("is_late", "size"),
    late_rate=("is_late", "mean"),
    avg_days_to_pay=("days_to_pay", "mean"),
)
print(f"\nOverall late rate: {overall_late_rate:.1%}")
print(late_by_terms)

late_by_vendor = (
    payments.groupby(["vendor", "payment_terms"])
    .agg(late_rate=("is_late", "mean"),
         avg_days_late=("days_late", lambda s: s[s > 0].mean()))
    .reset_index()
    .sort_values("late_rate")
)
print(late_by_vendor)

terms_colors = {"Net 15": ORANGE, "Net 30": BLUE, "Net 60": AQUA}
fig, ax = plt.subplots(figsize=(10, 7))
ax.barh(late_by_vendor["vendor"], late_by_vendor["late_rate"] * 100,
        color=late_by_vendor["payment_terms"].map(terms_colors), height=0.7)
ax.axvline(overall_late_rate * 100, color=GRAY, linestyle="--", linewidth=1.5)
ax.text(overall_late_rate * 100 + 0.8, -0.9,
        f"All vendors: {overall_late_rate:.0%}", color="#666666", fontsize=10)
for y, rate in enumerate(late_by_vendor["late_rate"]):
    ax.text(rate * 100 + 0.8, y, f"{rate:.0%}", va="center", fontsize=9)
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in terms_colors.values()]
ax.legend(handles, terms_colors.keys(), title="Payment terms", loc="lower right")
plt.title("Net 15 Vendors Are Paid Late Far More Often")
plt.xlabel("Invoices paid late (%)")
plt.ylabel("Vendor")
ax.set_xlim(0, 80)
plt.tight_layout()
plt.savefig("charts/q1_late_payments_by_vendor.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: Net 15 invoices are paid late 51% of the time vs. 28% for Net 30
# and 26% for Net 60; Suncoast Travel Group is worst at 67% late, about
# 20 days late on average.


# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Which departments spend the most, and on what?
# The four biggest categories are shown; the four small ones are grouped as
# "Other" so the stacked bars stay readable.
top_categories = ["Software", "Consulting", "Equipment", "Marketing"]
df["category_group"] = df["expense_category"].where(
    df["expense_category"].isin(top_categories), "Other"
)
dept_spend = df.pivot_table(index="department", columns="category_group",
                            values="amount", aggfunc="sum").fillna(0)
dept_spend = dept_spend[top_categories + ["Other"]]
dept_spend["total"] = dept_spend.sum(axis=1)
dept_spend = dept_spend.sort_values("total")
print("\nSpend by department and category:")
print(dept_spend.round(0))
print((dept_spend["total"] / total_spend).round(3))

group_colors = [BLUE, ORANGE, AQUA, YELLOW, GRAY]
fig, ax = plt.subplots(figsize=(10, 6))
left = pd.Series(0.0, index=dept_spend.index)
for category, color in zip(top_categories + ["Other"], group_colors):
    ax.barh(dept_spend.index, dept_spend[category], left=left, color=color,
            label=category, height=0.7, edgecolor="white", linewidth=1.5)
    left += dept_spend[category]
for y, total in enumerate(dept_spend["total"]):
    ax.text(total + 50_000, y, f"{dollars(total)} ({total / total_spend:.0%})",
            va="center", fontsize=9)
ax.xaxis.set_major_formatter(mticker.FuncFormatter(dollars))
ax.set_xlim(0, dept_spend["total"].max() * 1.25)
ax.legend(title="Expense category", loc="lower right")
plt.title("IT Spends the Most, and Two-Thirds of It Is Software")
plt.xlabel("Net spend in 2025 (USD)")
plt.ylabel("Department")
plt.tight_layout()
plt.savefig("charts/q2_department_spend_by_category.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: IT spent $4.9M (25% of all spend), and 65% of that was Software;
# Software ($6.0M, 30%) and Consulting ($5.3M, 27%) are the company's two
# biggest cost categories.


# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Does spending jump at the start or end of the year?
monthly = df.groupby("month")["amount"].sum()
monthly_avg = monthly.mean()
pct_vs_avg = (monthly / monthly_avg - 1) * 100
software_monthly = df[df["expense_category"] == "Software"].groupby("month")["amount"].sum()
print("\nMonthly spend vs. average (%):")
print(pd.DataFrame({"spend": monthly.round(0), "pct_vs_avg": pct_vs_avg.round(1),
                    "software": software_monthly.round(0)}))

month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(monthly.index, monthly.values, color=BLUE, linewidth=2.5,
        marker="o", markersize=8, label="Total spend")
ax.plot(software_monthly.index, software_monthly.values, color=ORANGE,
        linewidth=2.5, marker="o", markersize=8, label="Software only")
ax.axhline(monthly_avg, color=GRAY, linestyle="--", linewidth=1.5,
           label=f"Monthly average ({dollars(monthly_avg)})")
ax.annotate(f"Jan: +{pct_vs_avg[1]:.0f}% vs. avg", (1, monthly[1]),
            xytext=(1.6, monthly[1] + 80_000), fontsize=10)
ax.annotate(f"Dec: +{pct_vs_avg[12]:.0f}%", (12, monthly[12]),
            xytext=(10.0, monthly[12] + 150_000), fontsize=10)
ax.set_xticks(range(1, 13))
ax.set_xticklabels(month_names)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(dollars))
ax.set_ylim(0, monthly.max() * 1.2)
ax.legend(loc="upper center")
plt.title("Spending Spikes in January and December")
plt.xlabel("Invoice month (2025)")
plt.ylabel("Net spend (USD)")
plt.tight_layout()
plt.savefig("charts/q3_monthly_spend.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: January spend ($2.8M) was 71% above the monthly average and
# December ($2.4M) 46% above; Software alone jumped to $1.35M in January,
# more than 3x its typical month, pointing to annual renewals.

# ── 8. BUSINESS QUESTION 4 ────────────────────────────────────
# How much money was put at risk by invoices entered twice, and with which vendors?
dup_by_vendor = (
    duplicate_rows.groupby("vendor")["amount"]
    .agg(duplicates="size", amount="sum")
    .sort_values("amount")
)
print("\nDuplicate invoices by vendor:")
print(dup_by_vendor)
dup_total = duplicate_rows["amount"].sum()

fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(dup_by_vendor.index, dup_by_vendor["amount"], color=BLUE, height=0.7)
for y, (count, amount) in enumerate(zip(dup_by_vendor["duplicates"], dup_by_vendor["amount"])):
    ax.text(amount + 400, y, f"{dollars(amount)} ({count} invoice{'s' if count > 1 else ''})",
            va="center", fontsize=9)
ax.xaxis.set_major_formatter(mticker.FuncFormatter(dollars))
ax.set_xlim(0, dup_by_vendor["amount"].max() * 1.35)
plt.title(f"{len(duplicate_rows)} Invoices Entered Twice: {dollars(dup_total)} at Risk")
plt.xlabel("Value of duplicate invoices (USD)")
plt.ylabel("Vendor")
plt.tight_layout()
plt.savefig("charts/q4_duplicate_invoices.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: 40 invoices ($135,057) were entered twice; Redfern Equipment
# alone accounts for $36,604 (27%), and five vendors account for 77% of it.

#.
# ── 9. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")

# retail_analysis.py
# Beginner-friendly, step-by-step solution for the Retail Sales Data Analysis project
# -------------------------------------------------------------
# This script is designed to be run from VS Code on Windows.
# It saves all outputs (tables, charts, cleaned data, PDF with visuals, profiling HTML) under /outputs.
# Paths are relative to this file, so you can place this whole folder anywhere.

from __future__ import annotations

import os
import sys
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from textwrap import dedent
from matplotlib.backends.backend_pdf import PdfPages

# ------------------------------
# 0) Project Paths (edit if needed)
# ------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
OUTPUTS_DIR = PROJECT_DIR / "outputs"
FIGS_DIR = OUTPUTS_DIR / "figures"
TABLES_DIR = OUTPUTS_DIR / "tables"
REPORT_DIR = OUTPUTS_DIR / "report"
CLEANED_DIR = OUTPUTS_DIR / "cleaned"

for d in [OUTPUTS_DIR, FIGS_DIR, TABLES_DIR, REPORT_DIR, CLEANED_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Your CSV file (put it into data/)
CSV_PATH = DATA_DIR / "retail_sales_dataset_custom.csv"

if not CSV_PATH.exists():
    print(f"[ERROR] Dataset not found at: {CSV_PATH}")
    print("Copy your dataset to the 'data' folder and make sure it's named 'retail_sales_dataset_custom.csv'.")
    sys.exit(1)

# ------------------------------
# Helper: nice printing
# ------------------------------
def divider(title: str = ""):
    line = "=" * 80
    if title:
        print(f"\n{line}\n{title}\n{line}")
    else:
        print(f"\n{line}")

def save_table(df: pd.DataFrame, name: str):
    out = TABLES_DIR / f"{name}.csv"
    df.to_csv(out, index=False)
    print(f"[Saved] {out}")

def save_fig_current(name: str):
    out = FIGS_DIR / f"{name}.png"
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"[Saved] {out}")

# ------------------------------
# 1.1 Load & Inspect Data
# ------------------------------
divider("1.1 Load & Inspect Data")
df = pd.read_csv(CSV_PATH)
print("First 10 rows:")
print(df.head(10))
print("\nLast 10 rows:")
print(df.tail(10))
print("\nShape (rows, cols):", df.shape)
print("\nColumns:", list(df.columns))
print("\nRandom sample of 5 rows:")
print(df.sample(5, random_state=42))

# Number of rows with sales (Price * Quantity) > 100  (using raw values; NaNs ignored)
sales_over_100 = (df["Price"] * df["Quantity"]).gt(100).sum(skipna=True)
print("\nRows with Price*Quantity > 100:", sales_over_100)

# ------------------------------
# 1.2 Basic Information
# ------------------------------
divider("1.2 Basic Information")
print("\n.info():")
print(df.info())

print("\n.describe() for numeric columns:")
print(df.describe())

# Unique counts per column
unique_counts = df.nunique(dropna=False).rename("unique_count").reset_index(name="column")
print("\nUnique counts per column:")
print(unique_counts)
save_table(unique_counts, "unique_counts")

# Most frequent Category
if "Category" in df.columns:
    most_freq_cat = df["Category"].mode(dropna=True).iat[0]
    print("\nMost frequent Category:", most_freq_cat)

# Earliest and latest Date (will parse later as datetime too)
earliest_date = pd.to_datetime(df["Date"], errors="coerce").min()
latest_date = pd.to_datetime(df["Date"], errors="coerce").max()
print("\nEarliest Date:", earliest_date)
print("Latest Date:", latest_date)

# Average quantity sold per transaction (ignores NaN)
avg_qty = df["Quantity"].mean()
print("\nAverage quantity per transaction:", round(avg_qty, 2))

# Number of transactions per year
years = pd.to_datetime(df["Date"], errors="coerce").dt.year
tx_per_year = years.value_counts(dropna=False).sort_index().rename_axis("Year").rename("Transactions").reset_index()
print("\nTransactions per year:")
print(tx_per_year)
save_table(tx_per_year, "transactions_per_year")

# ydata-profiling report as HTML (optional but recommended)
try:
    from ydata_profiling import ProfileReport
    profile = ProfileReport(df, title="Retail Sales Profiling Report", explorative=True)
    profile_out = REPORT_DIR / "profiling_report.html"
    profile.to_file(str(profile_out))
    print(f"\n[Saved] {profile_out}")
except Exception as e:
    print("\n[Note] ydata-profiling not installed or failed to run. Install with: pip install ydata-profiling")
    print("Error:", e)

# ------------------------------
# 1.3 Missing Data & Duplicates
# ------------------------------
divider("1.3 Missing Data & Duplicates")
missing_per_col = df.isna().sum().rename("missing").reset_index(name="column")
print("\nMissing values per column:")
print(missing_per_col)
save_table(missing_per_col, "missing_per_column")

before_dedup = len(df)
df = df.drop_duplicates()
after_dedup = len(df)
print(f"\nDropped duplicates: {before_dedup - after_dedup} rows")

# Fill numeric NaNs (Price, Quantity, Customer_Age, if any) with mean
numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
df[numeric_cols] = df[numeric_cols].apply(lambda s: s.fillna(s.mean()))

# Fill categorical NaNs with mode
categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()
for c in categorical_cols:
    mode_val = df[c].mode(dropna=True)
    if not mode_val.empty:
        df[c] = df[c].fillna(mode_val.iat[0])

# Count rows changed after filling missing data (any row that previously had NaN anywhere)
# We'll detect rows that had at least one NaN before filling
# (We use the original missing mask from earlier - recompute for clarity)
was_missing_mask = pd.read_csv(CSV_PATH).isna().any(axis=1)
rows_changed = int(was_missing_mask.sum())
print("\nRows changed after filling missing data:", rows_changed)

# Remove Holiday_Flag column if exists
if "Holiday_Flag" in df.columns:
    df = df.drop(columns=["Holiday_Flag"])
    print("\nRemoved 'Holiday_Flag' column.")

# ------------------------------
# 1.4 Data Type Conversion
# ------------------------------
divider("1.4 Data Type Conversion")
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
for cat_col in ["Category", "Payment_Method"]:
    if cat_col in df.columns:
        df[cat_col] = df[cat_col].astype("category")

# Ensure Price & Quantity numeric
df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")

print(df.dtypes)

# ------------------------------
# 1.5 Feature Engineering
# ------------------------------
divider("1.5 Feature Engineering")
df["Total_Sales"] = df["Price"] * df["Quantity"]
df["Month"] = df["Date"].dt.month
df["Year"] = df["Date"].dt.year
df["DayOfWeek"] = df["Date"].dt.day_name()
df["Is_Weekend"] = df["DayOfWeek"].isin(["Saturday", "Sunday"])
# Price per Quantity = Total_Sales / Quantity  (same as Price if Quantity>0)
df["Price_per_Quantity"] = np.where(df["Quantity"] == 0, np.nan, df["Total_Sales"] / df["Quantity"])
df["Sale_Flag"] = np.where(df["Total_Sales"] > 500, "High Sale", "Low Sale")
print(df[["Price","Quantity","Total_Sales","Month","Year","DayOfWeek","Is_Weekend","Price_per_Quantity","Sale_Flag"]].head())

# ------------------------------
# 1.6 Summary Statistics
# ------------------------------
divider("1.6 Summary Statistics")
total_revenue = df["Total_Sales"].sum()
avg_order_value = df["Total_Sales"].mean()
highest_tx = df["Total_Sales"].max()
lowest_tx = df["Total_Sales"].min()

sales_by_category = df.groupby("Category", observed=False)["Total_Sales"].sum().reset_index().sort_values("Total_Sales", ascending=False)
store_revenue = df.groupby("Store", observed=False)["Total_Sales"].sum().reset_index().sort_values("Total_Sales", ascending=False)
payment_counts = df["Payment_Method"].value_counts().rename_axis("Payment_Method").rename("Count").reset_index()

weekend_avg_revenue = df.loc[df["Is_Weekend"], "Total_Sales"].mean()

print("Total revenue:", round(total_revenue, 2))
print("Average order value:", round(avg_order_value, 2))
print("Highest single transaction:", round(highest_tx, 2))
print("Lowest single transaction:", round(lowest_tx, 2))
print("\nTotal sales per category:\n", sales_by_category)
print("\nStore revenue (desc):\n", store_revenue)
print("\nMost common payment method:\n", payment_counts.head(1))
print("\nAverage revenue for weekend sales:", round(weekend_avg_revenue, 2))

save_table(sales_by_category, "sales_by_category")
save_table(store_revenue, "store_revenue")
save_table(payment_counts, "payment_method_counts")

# ------------------------------
# 1.7 Grouping & Aggregation
# ------------------------------
divider("1.7 Grouping & Aggregation")

sales_per_month = df.groupby(["Year","Month"], observed=False)["Total_Sales"].sum().reset_index().sort_values(["Year","Month"])
sales_per_category = df.groupby("Category", observed=False)["Total_Sales"].sum().reset_index().sort_values("Total_Sales", ascending=False)
sales_per_payment = df.groupby("Payment_Method", observed=False)["Total_Sales"].sum().reset_index().sort_values("Total_Sales", ascending=False)
avg_price_per_category = df.groupby("Category", observed=False)["Price"].mean().reset_index().sort_values("Price", ascending=False)

product_revenue = df.groupby("Product", observed=False)["Total_Sales"].sum().reset_index()
top3_products = product_revenue.sort_values("Total_Sales", ascending=False).head(3)
bottom3_products = product_revenue.sort_values("Total_Sales", ascending=True).head(3)

tx_per_month = df.groupby(["Year","Month"], observed=False).size().rename("Transactions").reset_index()
revenue_per_store_year = df.groupby(["Year","Store"], observed=False)["Total_Sales"].sum().reset_index()
avg_qty_per_payment = df.groupby("Payment_Method", observed=False)["Quantity"].mean().reset_index()

for name, table in [
    ("sales_per_month", sales_per_month),
    ("sales_per_category", sales_per_category),
    ("sales_per_payment", sales_per_payment),
    ("avg_price_per_category", avg_price_per_category),
    ("top3_products_by_revenue", top3_products),
    ("bottom3_products_by_revenue", bottom3_products),
    ("transactions_per_month", tx_per_month),
    ("revenue_per_store_per_year", revenue_per_store_year),
    ("avg_quantity_per_payment_method", avg_qty_per_payment),
]:
    save_table(table, name)

# ------------------------------
# 1.8 Sorting & Filtering
# ------------------------------
divider("1.8 Sorting & Filtering")
sorted_products = product_revenue.sort_values("Total_Sales", ascending=False)
save_table(sorted_products, "products_sorted_by_total_sales")

above_500 = df[df["Total_Sales"] > 500]
save_table(above_500, "transactions_above_500")

weekend_tx = df[df["Is_Weekend"]]
save_table(weekend_tx, "transactions_weekend")

credit_card_tx = df[df["Payment_Method"].str.contains("Credit", na=False)]
save_table(credit_card_tx, "transactions_credit_card")

electronics_tx = df[df["Category"].astype(str).str.contains("Electronics", na=False)]
save_table(electronics_tx, "transactions_electronics")

top5_weekend = weekend_tx.sort_values("Total_Sales", ascending=False).head(5)
save_table(top5_weekend, "top5_weekend_transactions")

# ------------------------------
# 1.9 NumPy Operations
# ------------------------------
divider("1.9 NumPy Operations")
ts = df["Total_Sales"].to_numpy()

ts_mean = np.nanmean(ts)
ts_median = np.nanmedian(ts)
ts_std = np.nanstd(ts)
ts_max = np.nanmax(ts)
ts_min = np.nanmin(ts)

print("Total_Sales mean / median / std:", round(ts_mean,2), round(ts_median,2), round(ts_std,2))
print("Total_Sales max / min:", round(ts_max,2), round(ts_min,2))

prices_np = df["Price"].to_numpy()
np.save(CLEANED_DIR / "prices_np.npy", prices_np)
print(f"[Saved] {CLEANED_DIR / 'prices_np.npy'} (NumPy array of prices)")

# Normalize Customer Age (fill NaN with mean first, then Min-Max)
if "Customer_Age" in df.columns:
    age = df["Customer_Age"].to_numpy()
    # Already filled NaN earlier; ensure again
    avg_age = np.nanmean(age)
    age = np.where(np.isnan(age), avg_age, age)
    min_age, max_age = float(np.min(age)), float(np.max(age))
    df["Customer_Age_Norm"] = (age - min_age) / (max_age - min_age) if max_age > min_age else 0.0
    print("Customer_Age normalized using Min-Max -> 'Customer_Age_Norm'")

# ------------------------------
# 1.10 Matplotlib Visualizations
# ------------------------------
divider("1.10 Matplotlib Visualizations")
plt.figure()
monthly = sales_per_month.copy()
monthly["YearMonth"] = pd.to_datetime(monthly["Year"].astype(str) + "-" + monthly["Month"].astype(str) + "-01")
monthly = monthly.sort_values("YearMonth")
plt.plot(monthly["YearMonth"], monthly["Total_Sales"])
plt.title("Total Sales per Month")
plt.xlabel("Month")
plt.ylabel("Total Sales")
save_fig_current("line_total_sales_per_month")
plt.close()

plt.figure()
plt.bar(sales_per_category["Category"].astype(str), sales_per_category["Total_Sales"])
plt.title("Total Sales per Category")
plt.xlabel("Category")
plt.ylabel("Total Sales")
plt.xticks(rotation=45, ha="right")
save_fig_current("bar_total_sales_per_category")
plt.close()

plt.figure()
pm = sales_per_payment.copy()
plt.pie(pm["Total_Sales"], labels=pm["Payment_Method"], autopct="%1.1f%%", startangle=90)
plt.title("Revenue Share by Payment Method")
plt.axis("equal")
save_fig_current("pie_revenue_share_payment_method")
plt.close()

plt.figure()
top5 = product_revenue.sort_values("Total_Sales", ascending=False).head(5)
plt.barh(top5["Product"], top5["Total_Sales"])
plt.title("Top 5 Products by Sales")
plt.xlabel("Total Sales")
plt.ylabel("Product")
plt.gca().invert_yaxis()
save_fig_current("hbar_top5_products")
plt.close()

plt.figure()
plt.scatter(df["Price"], df["Quantity"])
plt.title("Price vs Quantity")
plt.xlabel("Price")
plt.ylabel("Quantity")
save_fig_current("scatter_price_vs_quantity")
plt.close()

plt.figure()
# Stacked bar chart: total sales by category and month
cat_month = df.groupby(["Category","Month"], observed=False)["Total_Sales"].sum().unstack(fill_value=0)
cat_month.plot(kind="bar", stacked=True, figsize=(8,5), legend=True)
plt.title("Total Sales by Category and Month (Stacked)")
plt.xlabel("Category")
plt.ylabel("Total Sales")
plt.tight_layout()
save_fig_current("stacked_total_sales_category_month")
plt.close()

# ------------------------------
# 1.11 Seaborn Visualizations
# ------------------------------
divider("1.11 Seaborn Visualizations")
sns.set_theme()

plt.figure()
sns.histplot(df["Price"].dropna(), kde=False, bins=30)
plt.title("Histogram of Product Prices")
plt.xlabel("Price")
plt.ylabel("Frequency")
save_fig_current("sns_hist_price")
plt.close()

plt.figure()
sns.boxplot(data=df, x="Category", y="Total_Sales")
plt.title("Total Sales by Category (Boxplot)")
plt.xticks(rotation=45, ha="right")
save_fig_current("sns_box_total_sales_by_category")
plt.close()

plt.figure()
sns.countplot(data=df, x="Payment_Method")
plt.title("Transactions per Payment Method")
plt.xticks(rotation=45, ha="right")
save_fig_current("sns_count_payment_method")
plt.close()

plt.figure()
corr = df.select_dtypes(include=["number"]).corr(numeric_only=True)
sns.heatmap(corr, annot=False, cmap="viridis")
plt.title("Correlation Heatmap (Numeric Columns)")
save_fig_current("sns_heatmap_corr")
plt.close()

plt.figure()
# Barplot: average total sales by day of week (ensure proper order)
day_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
avg_by_day = df.groupby("DayOfWeek", observed=False)["Total_Sales"].mean().reindex(day_order)
sns.barplot(x=avg_by_day.index, y=avg_by_day.values)
plt.title("Average Total Sales by Day of Week")
plt.xticks(rotation=30, ha="right")
save_fig_current("sns_bar_avg_total_sales_by_day")
plt.close()

plt.figure()
sns.violinplot(data=df, x="Category", y="Quantity")
plt.title("Quantity Distribution by Category (Violin)")
plt.xticks(rotation=45, ha="right")
save_fig_current("sns_violin_qty_by_category")
plt.close()

plt.figure()
sns.pairplot(df[["Price","Quantity","Total_Sales"]].dropna())
plt.suptitle("Pairplot: Price, Quantity, Total Sales", y=1.02)
plt.tight_layout()
# pairplot saves via .fig
pairplot_path = FIGS_DIR / "sns_pairplot_price_qty_total.png"
plt.gcf().savefig(pairplot_path, dpi=150, bbox_inches="tight")
print(f"[Saved] {pairplot_path}")
plt.close()

# ------------------------------
# 1.12 Normalize and Visualize Customer Age
# ------------------------------
divider("1.12 Normalize and Visualize Customer Age")
# Already created 'Customer_Age_Norm' in 1.9
if "Customer_Age" in df.columns and "Customer_Age_Norm" in df.columns:
    plt.figure()
    sns.boxplot(y=df["Customer_Age"].dropna())
    plt.title("Customer Age - Before Normalization")
    save_fig_current("age_box_before_norm")
    plt.close()

    plt.figure()
    sns.boxplot(y=df["Customer_Age_Norm"].dropna())
    plt.title("Customer Age - After Normalization")
    save_fig_current("age_box_after_norm")
    plt.close()

# Save cleaned dataset
cleaned_csv = CLEANED_DIR / "retail_cleaned.csv"
df.to_csv(cleaned_csv, index=False)
print(f"[Saved] {cleaned_csv}")

# ------------------------------
# 1.13 Final Insights
# ------------------------------
divider("1.13 Final Insights")
insights = []

# Which category earns the most?
cat_top = sales_by_category.iloc[0]["Category"]
insights.append(f"Category with the highest revenue: {cat_top}")

# Which payment method is most common?
pm_common = payment_counts.iloc[0]["Payment_Method"]
insights.append(f"Most common payment method: {pm_common}")

# Which month has the highest revenue?
# We'll combine across years by using Month only
month_rev = df.groupby("Month", observed=False)["Total_Sales"].sum().reset_index().sort_values("Total_Sales", ascending=False)
top_month = int(month_rev.iloc[0]["Month"])
insights.append(f"Month with highest total revenue (across years): {top_month}")

# Average spending on weekends
insights.append(f"Average weekend order value: {round(weekend_avg_revenue, 2)}")

# Best store by revenue
best_store = store_revenue.iloc[0]["Store"]
worst_store = store_revenue.iloc[-1]["Store"]
insights.append(f"Best performing store: {best_store}")
insights.append(f"Lowest performing store: {worst_store}")

# Most profitable product (by total revenue)
top_product = top3_products.iloc[0]["Product"]
insights.append(f"Most profitable product: {top_product}")

# Category with most consistent sales (lowest std of Total_Sales per transaction)
cat_std = df.groupby("Category", observed=False)["Total_Sales"].std().reset_index().sort_values("Total_Sales")
consistent_cat = cat_std.iloc[0]["Category"]
insights.append(f"Category with most consistent transaction sales: {consistent_cat}")

# Which months have the lowest sales (across years)
bottom_month = int(month_rev.iloc[-1]["Month"])
insights.append(f"Month with lowest total revenue (across years): {bottom_month}")

# Write insights to a text file
insights_text = "\n".join(f"- {i}" for i in insights)
with open(REPORT_DIR / "final_insights.txt", "w", encoding="utf-8") as f:
    f.write("Final Insights\n")
    f.write("=================\n\n")
    f.write(insights_text + "\n")

print("\nFinal Insights:")
print(insights_text)

# ------------------------------
# 1.14 Save All Visuals to a Single PDF
# ------------------------------
divider("1.14 Save Visuals to a Single PDF")
pdf_path = REPORT_DIR / "visuals_report.pdf"
with PdfPages(pdf_path) as pdf:
    for img_name in sorted(os.listdir(FIGS_DIR)):
        if img_name.lower().endswith(".png"):
            img_path = FIGS_DIR / img_name
            fig = plt.figure()
            img = plt.imread(img_path)
            plt.imshow(img)
            plt.axis("off")
            plt.title(img_name)
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
print(f"[Saved] {pdf_path}")

divider("All tasks completed ✅")
print("Check the 'outputs' folder for results.")

# ============================================================
# PymeFinance – Exploratory Data Analysis & Anomaly Detection
# Author: Erick A. Pérez Ortiz
# Tools: Python 3.12 | Pandas | Matplotlib | Seaborn
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

# ── 1. Dataset ───────────────────────────────────────────────
data = {
    "transaction_id": [
        "T001","T002","T003","T004","T005","T006","T007","T008","T009","T010",
        "T011","T012","T013","T014","T015","T016","T017","T018","T019","T020",
        "T021","T022","T023","T024","T025","T026","T027","T028","T029","T030"
    ],
    "date": [
        "2024-01-05","2024-01-08","2024-01-12","2024-01-15","2024-01-20",
        "2024-01-25","2024-02-03","2024-02-07","2024-02-10","2024-02-14",
        "2024-02-18","2024-02-22","2024-03-01","2024-03-05","2024-03-09",
        "2024-03-13","2024-03-17","2024-03-21","2024-03-25","2024-03-28",
        "2024-04-02","2024-04-06","2024-04-10","2024-04-14","2024-04-18",
        "2024-04-22","2024-04-26","2024-04-30","2024-05-04","2024-05-08"
    ],
    "category": [
        "Ventas","Alquiler","Suministros","Ventas","Servicios",
        "Nómina","Ventas","Suministros","Marketing","Servicios",
        "Nómina","Ventas","Ventas","Alquiler","Suministros",
        "Servicios","Marketing","Nómina","Ventas","Servicios",
        "Ventas","Suministros","Nómina","Marketing","Servicios",
        "Ventas","Alquiler","Suministros","Ventas","Nómina"
    ],
    "type": [
        "Ingreso","Gasto","Gasto","Ingreso","Ingreso",
        "Gasto","Ingreso","Gasto","Gasto","Ingreso",
        "Gasto","Ingreso","Ingreso","Gasto","Gasto",
        "Ingreso","Gasto","Gasto","Ingreso","Ingreso",
        "Ingreso","Gasto","Gasto","Gasto","Ingreso",
        "Ingreso","Gasto","Gasto","Ingreso","Gasto"
    ],
    "amount": [
        4500,1200,340,3200,1800,2500,5100,210,600,2200,
        2500,4800,3900,1200,415,1500,750,2500,6200,980,
        4100,290,2500,500,1700,3600,1200,180,5500,2500
    ],
    "status": [
        "Completado","Completado","Completado","Completado","Completado",
        "Completado","Completado","Completado","Completado","Completado",
        "Completado","Completado","Pendiente","Completado","Completado",
        "Completado","Completado","Completado","Completado","Pendiente",
        "Completado","Completado","Completado","Completado","Completado",
        "Pendiente","Completado","Completado","Completado","Completado"
    ]
}

df = pd.DataFrame(data)
df["date"]  = pd.to_datetime(df["date"])
df["month"] = df["date"].dt.to_period("M").astype(str)

# ── 2. Exploratory summary ───────────────────────────────────
print("=" * 55)
print("  PYМEFINANCE — EXPLORATORY DATA ANALYSIS")
print("=" * 55)

print("\n📋 Dataset shape:", df.shape)
print("\n📊 Data types:\n", df.dtypes)
print("\n📈 Amount statistics:\n", df["amount"].describe().round(2))

total_income   = df[df["type"] == "Ingreso"]["amount"].sum()
total_expenses = df[df["type"] == "Gasto"]["amount"].sum()
net_profit     = total_income - total_expenses

print(f"\n💰 Total Income   : ${total_income:,.2f}")
print(f"💸 Total Expenses : ${total_expenses:,.2f}")
print(f"📦 Net Profit     : ${net_profit:,.2f}")
print(f"\n⚠️  Pending transactions: {(df['status'] == 'Pendiente').sum()}")

# ── 3. Monthly summary ───────────────────────────────────────
monthly = df.groupby(["month", "type"])["amount"].sum().unstack(fill_value=0)
monthly["net"] = monthly.get("Ingreso", 0) - monthly.get("Gasto", 0)
print("\n📅 Monthly Summary:\n", monthly)

# ── 4. Anomaly detection (IQR method) ────────────────────────
Q1  = df["amount"].quantile(0.25)
Q3  = df["amount"].quantile(0.75)
IQR = Q3 - Q1
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

anomalies = df[(df["amount"] < lower) | (df["amount"] > upper)]
print(f"\n🔍 Anomaly Detection (IQR method)")
print(f"   Lower bound: ${lower:,.2f}  |  Upper bound: ${upper:,.2f}")
print(f"   Anomalies found: {len(anomalies)}")
if not anomalies.empty:
    print(anomalies[["transaction_id", "date", "category", "amount"]])

# ── 5. Visualizations ────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="muted")
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("PymeFinance 2024 — Financial Analysis Dashboard",
             fontsize=15, fontweight="bold", y=1.01)

# Chart 1 — Income vs Expenses by month (grouped bar)
ax1 = axes[0, 0]
monthly_plot = monthly[["Ingreso", "Gasto"]].copy()
monthly_plot.plot(kind="bar", ax=ax1, color=["#2E75B6", "#C0392B"],
                  edgecolor="white", width=0.65)
ax1.set_title("Income vs Expenses by Month", fontweight="bold")
ax1.set_xlabel("Month"); ax1.set_ylabel("Amount ($)")
ax1.yaxis.set_major_formatter(mticker.FuncFormatter(
    lambda x, _: f"${x:,.0f}"))
ax1.set_xticklabels(ax1.get_xticklabels(), rotation=30)
ax1.legend(["Income", "Expenses"])

# Chart 2 — Net profit trend (line)
ax2 = axes[0, 1]
ax2.plot(monthly.index, monthly["net"], marker="o", linewidth=2.5,
         color="#1E8449", markersize=8, markerfacecolor="white",
         markeredgewidth=2)
ax2.fill_between(monthly.index, monthly["net"], alpha=0.15, color="#1E8449")
ax2.set_title("Monthly Net Profit Trend", fontweight="bold")
ax2.set_xlabel("Month"); ax2.set_ylabel("Net Profit ($)")
ax2.yaxis.set_major_formatter(mticker.FuncFormatter(
    lambda x, _: f"${x:,.0f}"))
for i, (x, y) in enumerate(zip(monthly.index, monthly["net"])):
    ax2.annotate(f"${y:,.0f}", (x, y),
                 textcoords="offset points", xytext=(0, 10),
                 ha="center", fontsize=8)

# Chart 3 — Amount distribution by category (horizontal bar)
ax3 = axes[1, 0]
cat_totals = df.groupby("category")["amount"].sum().sort_values()
colors = ["#C0392B" if t == "Gasto" else "#2E75B6"
          for t in df.groupby("category")["type"].first().loc[cat_totals.index]]
cat_totals.plot(kind="barh", ax=ax3, color=colors, edgecolor="white")
ax3.set_title("Total Amount by Category", fontweight="bold")
ax3.set_xlabel("Total ($)")
ax3.xaxis.set_major_formatter(mticker.FuncFormatter(
    lambda x, _: f"${x:,.0f}"))

# Chart 4 — Boxplot: amount distribution with anomaly overlay
ax4 = axes[1, 1]
sns.boxplot(data=df, x="type", y="amount", ax=ax4,
            palette={"Ingreso": "#2E75B6", "Gasto": "#C0392B"},
            width=0.4)
if not anomalies.empty:
    for _, row in anomalies.iterrows():
        ax4.scatter(
            0 if row["type"] == "Ingreso" else 1,
            row["amount"],
            color="red", s=120, zorder=5,
            label="Anomaly" if _ == anomalies.index[0] else ""
        )
    ax4.legend()
ax4.set_title("Amount Distribution + Anomalies", fontweight="bold")
ax4.set_xlabel("Type"); ax4.set_ylabel("Amount ($)")
ax4.yaxis.set_major_formatter(mticker.FuncFormatter(
    lambda x, _: f"${x:,.0f}"))

plt.tight_layout()
plt.savefig("pyмefinance_analysis.png", dpi=150, bbox_inches="tight")
plt.show()
print("\n✅ Chart saved as pyмefinance_analysis.png")

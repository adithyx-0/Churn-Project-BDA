"""
Reads pre-computed CSVs from outputs/eda_stats/ and outputs/metrics/
(produced by EDA.scala and ChurnPipeline.scala) and draws matplotlib charts.
No Spark, no Pandas on raw data.
"""

import glob
import os

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd

EDA_STATS = "outputs/eda_stats"
METRICS   = "outputs/metrics"
OUT_PLOTS = "outputs/plots"

os.makedirs(OUT_PLOTS, exist_ok=True)


def read_csv(subdir: str) -> pd.DataFrame:
    """Read the single part-*.csv from a Spark output directory."""
    files = glob.glob(os.path.join(subdir, "part-*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV found in {subdir}")
    return pd.read_csv(files[0])


# ---------------------------------------------------------------------------
# Plot 1 — Overall churn distribution (bar + pie)
# ---------------------------------------------------------------------------
dist = read_csv(f"{EDA_STATS}/churn_distribution").sort_values("Churn")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].bar(dist["Churn"], dist["count"], color=["steelblue", "tomato"], width=0.4)
axes[0].set_title("Churn Count")
axes[0].set_xlabel("Churn")
axes[0].set_ylabel("Number of Customers")
for i, v in enumerate(dist["count"]):
    axes[0].text(i, v + 30, str(v), ha="center", fontweight="bold")

axes[1].pie(dist["count"], labels=dist["Churn"],
            autopct="%1.1f%%", colors=["steelblue", "tomato"], startangle=90)
axes[1].set_title("Churn Percentage")

plt.suptitle("Overall Churn Distribution", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUT_PLOTS}/churn_distribution.png", dpi=150)
plt.close()
print("Saved: churn_distribution.png")


# ---------------------------------------------------------------------------
# Plot 2 — Churn by Contract type (count + %)
# ---------------------------------------------------------------------------
contract_df = read_csv(f"{EDA_STATS}/churn_by_contract")
ct     = contract_df.pivot(index="Contract", columns="Churn", values="count").fillna(0)
ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
ct.plot(kind="bar", ax=axes[0], color=["steelblue", "tomato"], rot=15)
axes[0].set_title("Churn Count by Contract Type")
axes[0].set_ylabel("Number of Customers")
axes[0].legend(title="Churn")

ct_pct.plot(kind="bar", ax=axes[1], color=["steelblue", "tomato"], rot=15)
axes[1].set_title("Churn Rate (%) by Contract Type")
axes[1].set_ylabel("Percentage")
axes[1].yaxis.set_major_formatter(mtick.PercentFormatter())
axes[1].legend(title="Churn")

plt.suptitle("Contract Type vs Churn", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUT_PLOTS}/churn_by_contract.png", dpi=150)
plt.close()
print("Saved: churn_by_contract.png")


# ---------------------------------------------------------------------------
# Plot 3 — Churn by tenure group
# ---------------------------------------------------------------------------
tenure_df = read_csv(f"{EDA_STATS}/churn_by_tenure_group")
order = ["0-12 months", "13-24 months", "25-48 months", "49-72 months"]
tenure_df["tenure_group"] = pd.Categorical(
    tenure_df["tenure_group"], categories=order, ordered=True
)
tenure_df = tenure_df.sort_values("tenure_group")

tg     = tenure_df.pivot(index="tenure_group", columns="Churn", values="count").fillna(0)
tg_pct = tg.div(tg.sum(axis=1), axis=0) * 100

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
tg.plot(kind="bar", ax=axes[0], color=["steelblue", "tomato"], rot=15)
axes[0].set_title("Churn Count by Tenure Group")
axes[0].set_ylabel("Number of Customers")
axes[0].legend(title="Churn")

tg_pct.plot(kind="bar", ax=axes[1], color=["steelblue", "tomato"], rot=15)
axes[1].set_title("Churn Rate (%) by Tenure Group")
axes[1].set_ylabel("Percentage")
axes[1].yaxis.set_major_formatter(mtick.PercentFormatter())
axes[1].legend(title="Churn")

plt.suptitle("Tenure Group vs Churn", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUT_PLOTS}/churn_by_tenure.png", dpi=150)
plt.close()
print("Saved: churn_by_tenure.png")


# ---------------------------------------------------------------------------
# Plot 4 — Monthly charges: histogram bars + box-plot from 5-number summary
# ---------------------------------------------------------------------------
hist_df = read_csv(f"{EDA_STATS}/monthly_charges_hist")
qnt_df  = read_csv(f"{EDA_STATS}/monthly_charges_quantiles").sort_values("Churn")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for churn_val, color, lbl in [("No", "steelblue", "No Churn"), ("Yes", "tomato", "Churned")]:
    sub = hist_df[hist_df["Churn"] == churn_val].sort_values("bin")
    axes[0].bar(sub["bin"], sub["count"], width=4.5, alpha=0.7, color=color, label=lbl)
axes[0].set_title("Monthly Charges Distribution")
axes[0].set_xlabel("Monthly Charges ($)")
axes[0].set_ylabel("Number of Customers")
axes[0].legend()

bxp_stats, tick_labels = [], []
for _, row in qnt_df.iterrows():
    bxp_stats.append({
        "med":     float(row["median"]),
        "q1":      float(row["q25"]),
        "q3":      float(row["q75"]),
        "whislo":  float(row["min"]),
        "whishi":  float(row["max"]),
        "fliers":  []
    })
    tick_labels.append("No Churn" if row["Churn"] == "No" else "Churned")

bp = axes[1].bxp(bxp_stats, showfliers=False, patch_artist=True)
for patch, color in zip(bp["boxes"], ["steelblue", "tomato"]):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
axes[1].set_xticks(range(1, len(tick_labels) + 1))
axes[1].set_xticklabels(tick_labels)
axes[1].set_title("Monthly Charges Boxplot")
axes[1].set_ylabel("Monthly Charges ($)")

plt.suptitle("Monthly Charges vs Churn", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUT_PLOTS}/churn_by_monthlycharges.png", dpi=150)
plt.close()
print("Saved: churn_by_monthlycharges.png")


# ---------------------------------------------------------------------------
# Plot 5 — Churn by Internet Service type
# ---------------------------------------------------------------------------
internet_df = read_csv(f"{EDA_STATS}/churn_by_internetservice")
ig     = internet_df.pivot(index="InternetService", columns="Churn", values="count").fillna(0)
ig_pct = ig.div(ig.sum(axis=1), axis=0) * 100

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
ig.plot(kind="bar", ax=axes[0], color=["steelblue", "tomato"], rot=15)
axes[0].set_title("Churn Count by Internet Service")
axes[0].set_ylabel("Number of Customers")
axes[0].legend(title="Churn")

ig_pct.plot(kind="bar", ax=axes[1], color=["steelblue", "tomato"], rot=15)
axes[1].set_title("Churn Rate (%) by Internet Service")
axes[1].set_ylabel("Percentage")
axes[1].yaxis.set_major_formatter(mtick.PercentFormatter())
axes[1].legend(title="Churn")

plt.suptitle("Internet Service Type vs Churn", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUT_PLOTS}/churn_by_internetservice.png", dpi=150)
plt.close()
print("Saved: churn_by_internetservice.png")


# ---------------------------------------------------------------------------
# Plot 6 — Demographics: Senior Citizen + Gender
# ---------------------------------------------------------------------------
senior_df = read_csv(f"{EDA_STATS}/churn_by_senior")
senior_df["SeniorCitizen"] = senior_df["SeniorCitizen"].map({0: "Non-Senior", 1: "Senior"})
sg     = senior_df.pivot(index="SeniorCitizen", columns="Churn", values="count").fillna(0)
sg_pct = sg.div(sg.sum(axis=1), axis=0) * 100

gender_df = read_csv(f"{EDA_STATS}/churn_by_gender")
gg     = gender_df.pivot(index="gender", columns="Churn", values="count").fillna(0)
gg_pct = gg.div(gg.sum(axis=1), axis=0) * 100

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sg_pct.plot(kind="bar", ax=axes[0], color=["steelblue", "tomato"], rot=0)
axes[0].set_title("Churn Rate (%) by Senior Citizen Status")
axes[0].set_ylabel("Percentage")
axes[0].yaxis.set_major_formatter(mtick.PercentFormatter())
axes[0].legend(title="Churn")

gg_pct.plot(kind="bar", ax=axes[1], color=["steelblue", "tomato"], rot=0)
axes[1].set_title("Churn Rate (%) by Gender")
axes[1].set_ylabel("Percentage")
axes[1].yaxis.set_major_formatter(mtick.PercentFormatter())
axes[1].legend(title="Churn")

plt.suptitle("Demographics vs Churn", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUT_PLOTS}/churn_by_demographics.png", dpi=150)
plt.close()
print("Saved: churn_by_demographics.png")


# ---------------------------------------------------------------------------
# Plot 7 — Top 10 Feature Importances (from ChurnPipeline output)
# ---------------------------------------------------------------------------
fi_df = read_csv(f"{METRICS}/feature_importances") \
    .sort_values("Importance", ascending=False) \
    .head(10)

fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(fi_df["Feature"].iloc[::-1], fi_df["Importance"].iloc[::-1], color="steelblue")
ax.set_xlabel("Importance Score")
ax.set_title("Top 10 Feature Importances — Random Forest")
plt.tight_layout()
plt.savefig(f"{OUT_PLOTS}/feature_importances.png", dpi=150)
plt.close()
print("Saved: feature_importances.png")

print(f"\nAll 7 plots saved to {OUT_PLOTS}/")

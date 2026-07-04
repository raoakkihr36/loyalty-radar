import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110
OUT = "outputs/"

df = pd.read_csv("data/telco_churn.csv")

# Clean TotalCharges (has blank strings for new customers)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"])

print("Shape:", df.shape)
print("Churn rate: {:.1%}".format((df["Churn"] == "Yes").mean()))

# 1. Overall churn distribution
plt.figure(figsize=(5, 5))
df["Churn"].value_counts().plot(kind="pie", autopct="%1.1f%%", colors=["#2E86AB", "#E63946"])
plt.title("Customer Churn Distribution")
plt.ylabel("")
plt.tight_layout()
plt.savefig(OUT + "01_churn_distribution.png")
plt.close()

# 2. Churn by contract type
plt.figure(figsize=(7, 5))
ct = pd.crosstab(df["Contract"], df["Churn"], normalize="index") * 100
ct.plot(kind="bar", stacked=True, color=["#2E86AB", "#E63946"])
plt.title("Churn Rate by Contract Type")
plt.ylabel("Percentage")
plt.xticks(rotation=0)
plt.legend(title="Churn")
plt.tight_layout()
plt.savefig(OUT + "02_churn_by_contract.png")
plt.close()

# 3. Churn by tenure
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="tenure", hue="Churn", multiple="stack", bins=30, palette=["#2E86AB", "#E63946"])
plt.title("Churn by Customer Tenure (months)")
plt.tight_layout()
plt.savefig(OUT + "03_churn_by_tenure.png")
plt.close()

# 4. Churn by Internet Service
plt.figure(figsize=(7, 5))
ct2 = pd.crosstab(df["InternetService"], df["Churn"], normalize="index") * 100
ct2.plot(kind="bar", stacked=True, color=["#2E86AB", "#E63946"])
plt.title("Churn Rate by Internet Service Type")
plt.ylabel("Percentage")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(OUT + "04_churn_by_internet.png")
plt.close()

# 5. Monthly charges vs churn
plt.figure(figsize=(7, 5))
sns.boxplot(data=df, x="Churn", y="MonthlyCharges", palette=["#2E86AB", "#E63946"])
plt.title("Monthly Charges vs Churn")
plt.tight_layout()
plt.savefig(OUT + "05_monthlycharges_vs_churn.png")
plt.close()

# 6. Payment method vs churn
plt.figure(figsize=(8, 5))
ct3 = pd.crosstab(df["PaymentMethod"], df["Churn"], normalize="index") * 100
ct3["Yes"].sort_values(ascending=False).plot(kind="barh", color="#E63946")
plt.title("Churn Rate by Payment Method")
plt.xlabel("Churn %")
plt.tight_layout()
plt.savefig(OUT + "06_churn_by_payment.png")
plt.close()

print("Charts saved.")
df.to_csv("data/telco_churn_clean.csv", index=False)

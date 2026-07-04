"""
Customer Churn Prediction + Retention Recommendation Engine
Unique twist: not just predicting churn, but generating a
"Why this customer is at risk" explanation + suggested retention action
per customer - like a mini decision-support tool.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report, roc_curve
import joblib

OUT = "outputs/"
df = pd.read_csv("data/telco_churn_clean.csv")

y = (df["Churn"] == "Yes").astype(int)
drop_cols = ["customerID", "Churn"]
X = df.drop(columns=drop_cols)

cat_cols = X.select_dtypes(include="object").columns.tolist()
num_cols = X.select_dtypes(exclude="object").columns.tolist()

preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
], remainder="passthrough")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=10, random_state=42, class_weight="balanced"),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, max_depth=3, random_state=42),
}

results = {}
best_name, best_auc, best_pipe = None, 0, None
for name, clf in models.items():
    pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba)
    results[name] = auc
    print(f"{name}: ROC-AUC = {auc:.3f}")
    if auc > best_auc:
        best_auc, best_name, best_pipe = auc, name, pipe

print(f"\nBest model: {best_name} (ROC-AUC {best_auc:.3f})")
print("\nClassification report (best model):")
print(classification_report(y_test, best_pipe.predict(X_test)))

# ---------- ROC curve comparison ----------
plt.figure(figsize=(7, 6))
for name, clf in models.items():
    pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, proba)
    plt.plot(fpr, tpr, label=f"{name} (AUC={results[name]:.2f})")
plt.plot([0, 1], [0, 1], "k--", alpha=0.3)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison - Churn Models")
plt.legend()
plt.tight_layout()
plt.savefig(OUT + "07_roc_comparison.png")
plt.close()

# ---------- Feature importance (Random Forest) ----------
rf_pipe = Pipeline([("prep", preprocessor), ("clf", RandomForestClassifier(n_estimators=300, max_depth=10, random_state=42, class_weight="balanced"))])
rf_pipe.fit(X_train, y_train)
ohe = rf_pipe.named_steps["prep"].named_transformers_["cat"]
feat_names = list(ohe.get_feature_names_out(cat_cols)) + num_cols
importances = rf_pipe.named_steps["clf"].feature_importances_
imp_df = pd.DataFrame({"feature": feat_names, "importance": importances}).sort_values("importance", ascending=False).head(15)

plt.figure(figsize=(8, 6))
plt.barh(imp_df["feature"][::-1], imp_df["importance"][::-1], color="#457B9D")
plt.title("Top 15 Churn Drivers")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig(OUT + "08_feature_importance.png")
plt.close()
print("\nTop churn drivers:")
print(imp_df.head(8).to_string(index=False))

# ---------- UNIQUE PART: Retention Recommendation Engine ----------
def recommend_action(row):
    actions = []
    if row["Contract"] == "Month-to-month":
        actions.append("Offer 1-year contract discount")
    if row["InternetService"] == "Fiber optic" and row["TechSupport"] == "No":
        actions.append("Bundle free tech support")
    if row["PaymentMethod"] == "Electronic check":
        actions.append("Encourage switch to auto-pay for a small credit")
    if row["tenure"] < 6:
        actions.append("Onboarding check-in call (new customer)")
    if row["MonthlyCharges"] > 80:
        actions.append("Offer loyalty discount / bundle downgrade option")
    if not actions:
        actions.append("Monitor - low immediate risk")
    return "; ".join(actions[:2])

test_df = X_test.copy()
test_df["actual_churn"] = y_test.values
test_df["churn_probability"] = best_pipe.predict_proba(X_test)[:, 1]
test_df["risk_tier"] = pd.cut(test_df["churn_probability"], bins=[0, 0.3, 0.6, 1.0], labels=["Low", "Medium", "High"])
test_df["recommended_action"] = test_df.apply(recommend_action, axis=1)

sample_output = test_df.sort_values("churn_probability", ascending=False).head(15)
sample_output[["tenure", "Contract", "MonthlyCharges", "churn_probability", "risk_tier", "recommended_action"]].to_csv(
    OUT + "sample_high_risk_customers.csv", index=False
)
print("\nSample high-risk customers with recommendations saved.")
print(sample_output[["churn_probability", "risk_tier", "recommended_action"]].head(5).to_string(index=False))

joblib.dump(best_pipe, OUT + "churn_model.pkl")
print(f"\nBest model ({best_name}) saved.")

# Loyalty Radar — AI-Powered Customer Risk Detector

An end-to-end ML system that doesn't just predict which customers will churn — it tells you **why** and **what to do about it**.

## 🎯 Problem Statement
Telecom companies lose significant revenue to customer churn. Most churn models stop at a probability score. This project goes further: it ranks customers by risk tier and generates a **specific, actionable retention recommendation** per customer — turning a prediction into a decision-support tool.

## 📦 Dataset
Real-world IBM Telco Customer Churn dataset — 7,043 customers, 21 features (contract type, tenure, services subscribed, payment method, monthly/total charges).

## 🔍 Key Insights
- Overall churn rate: **26.5%**
- **Month-to-month contracts** are the single biggest churn driver — customers on long-term contracts churn far less.
- **Tenure** and **total charges** strongly predict loyalty — newer customers are highest risk.
- Customers without **Online Security** or **Tech Support** add-ons churn more — these services act as retention anchors.
- **Fiber optic** internet customers churn more than DSL customers, despite paying more — signaling a service/price mismatch worth investigating.

## 🛠️ Methodology
1. **Data Cleaning** — handled missing `TotalCharges` values, encoded categorical features
2. **EDA** — churn patterns by contract, tenure, internet service, payment method, charges
3. **Model Comparison** — Logistic Regression, Random Forest, Gradient Boosting (with class balancing for imbalanced churn data)
4. **Explainability** — feature importance ranking to surface top churn drivers
5. **Retention Recommendation Engine** *(unique addition)* — rule-based logic layered on top of model output that maps each high-risk customer to a specific suggested action (e.g., contract discount, tech-support bundle, auto-pay incentive)

## 📊 Results
| Model | ROC-AUC |
|---|---|
| **Logistic Regression** | **0.842** |
| Random Forest | 0.839 |
| Gradient Boosting | 0.838 |

## 💡 Why This Project Stands Out
Most churn-prediction portfolios stop at "here's the probability." This one closes the loop: for every flagged customer, it outputs a **risk tier (Low/Medium/High)** and a **recommended retention action**, mimicking how a real customer-success team would use the model in production — not just a classifier, but a decision-support layer.

## 🧰 Tools Used
Python · Pandas · Scikit-learn · Matplotlib · Seaborn

## 📁 Project Structure
```
churn_predictor/
├── data/
│   ├── telco_churn.csv
│   └── telco_churn_clean.csv
├── notebooks/
│   ├── eda.py
│   └── model_and_recommend.py
├── outputs/
│   ├── 01-08_*.png (charts)
│   ├── sample_high_risk_customers.csv
│   └── churn_model.pkl
└── README.md
```

---
**Author:** Alok | Data Analyst / AI Enthusiast

"""
============================================================
CodeAlpha Machine Learning Internship
TASK 1: Credit Scoring Model
============================================================
Objective : Predict an individual's creditworthiness using
            past financial data.
Approach  : Logistic Regression, Decision Tree, Random Forest
Metrics   : Precision, Recall, F1-Score, ROC-AUC
============================================================
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, precision_recall_curve,
    ConfusionMatrixDisplay, f1_score
)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

warnings.filterwarnings("ignore")
os.makedirs("outputs", exist_ok=True)

# ─────────────────────────────────────────────────────────
# 1. GENERATE / LOAD DATASET
# ─────────────────────────────────────────────────────────
print("=" * 60)
print("  TASK 1 — CREDIT SCORING MODEL")
print("=" * 60)

np.random.seed(42)
n_samples = 5000

# Simulate a realistic credit dataset
age            = np.random.randint(20, 70, n_samples)
income         = np.random.normal(50000, 20000, n_samples).clip(10000, 200000)
loan_amount    = np.random.normal(15000, 8000, n_samples).clip(1000, 80000)
debt_to_income = np.random.beta(2, 5, n_samples)                   # 0-1
payment_history= np.random.choice([0, 1], n_samples, p=[0.25, 0.75])  # 1=good
num_accounts   = np.random.randint(1, 15, n_samples)
credit_history = np.random.randint(0, 30, n_samples)               # years
missed_payments= np.random.randint(0, 5, n_samples)
employment_status = np.random.choice(
    ["employed", "self-employed", "unemployed"], n_samples, p=[0.65, 0.20, 0.15]
)

# Label: creditworthy = 1 (good), 0 (bad)
score = (
    0.30 * (income / 200000)
    + 0.20 * payment_history
    + 0.15 * (credit_history / 30)
    - 0.20 * debt_to_income
    - 0.10 * (missed_payments / 5)
    + 0.05 * (num_accounts / 15)
)
credit_label = (score + np.random.normal(0, 0.1, n_samples) > 0.35).astype(int)

df = pd.DataFrame({
    "age": age,
    "income": income.astype(int),
    "loan_amount": loan_amount.astype(int),
    "debt_to_income": debt_to_income.round(4),
    "payment_history": payment_history,
    "num_accounts": num_accounts,
    "credit_history_years": credit_history,
    "missed_payments": missed_payments,
    "employment_status": employment_status,
    "creditworthy": credit_label
})

print(f"\n✔  Dataset shape  : {df.shape}")
print(f"   Class balance  : {df['creditworthy'].value_counts().to_dict()}")
print(f"   Approval rate  : {df['creditworthy'].mean()*100:.1f}%\n")
print(df.head())

# ─────────────────────────────────────────────────────────
# 2. EXPLORATORY DATA ANALYSIS
# ─────────────────────────────────────────────────────────
print("\n[INFO] Running EDA …")

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Credit Scoring — Exploratory Data Analysis", fontsize=16, fontweight="bold")

# Distribution of income by label
axes[0, 0].hist(df[df.creditworthy == 1]["income"], bins=40, alpha=0.7, color="steelblue", label="Good")
axes[0, 0].hist(df[df.creditworthy == 0]["income"], bins=40, alpha=0.7, color="tomato",    label="Bad")
axes[0, 0].set_title("Income Distribution by Credit Label")
axes[0, 0].set_xlabel("Annual Income ($)")
axes[0, 0].legend()

# Debt-to-Income ratio
axes[0, 1].hist(df[df.creditworthy == 1]["debt_to_income"], bins=40, alpha=0.7, color="steelblue", label="Good")
axes[0, 1].hist(df[df.creditworthy == 0]["debt_to_income"], bins=40, alpha=0.7, color="tomato",    label="Bad")
axes[0, 1].set_title("Debt-to-Income Ratio by Credit Label")
axes[0, 1].set_xlabel("Debt-to-Income Ratio")
axes[0, 1].legend()

# Class balance
counts = df["creditworthy"].value_counts()
axes[0, 2].bar(["Bad Credit (0)", "Good Credit (1)"], counts.values,
               color=["tomato", "steelblue"], edgecolor="black")
axes[0, 2].set_title("Class Distribution")
axes[0, 2].set_ylabel("Count")
for i, v in enumerate(counts.values):
    axes[0, 2].text(i, v + 30, str(v), ha="center", fontweight="bold")

# Missed payments vs label
missed_pivot = df.groupby(["missed_payments", "creditworthy"]).size().unstack(fill_value=0)
missed_pivot.plot(kind="bar", ax=axes[1, 0], color=["tomato", "steelblue"], edgecolor="black")
axes[1, 0].set_title("Missed Payments vs Credit Label")
axes[1, 0].set_xlabel("Number of Missed Payments")
axes[1, 0].legend(["Bad Credit", "Good Credit"])

# Correlation heatmap (numeric only)
numeric_df = df.select_dtypes(include=[np.number])
corr = numeric_df.corr()
sns.heatmap(corr, ax=axes[1, 1], annot=True, fmt=".2f", cmap="coolwarm",
            linewidths=0.5, annot_kws={"size": 8})
axes[1, 1].set_title("Feature Correlation Matrix")

# Employment status breakdown
emp_credit = df.groupby("employment_status")["creditworthy"].mean().sort_values()
axes[1, 2].barh(emp_credit.index, emp_credit.values, color="steelblue", edgecolor="black")
axes[1, 2].set_title("Approval Rate by Employment Status")
axes[1, 2].set_xlabel("Approval Rate")

plt.tight_layout()
plt.savefig("outputs/eda_credit_scoring.png", dpi=150, bbox_inches="tight")
plt.close()
print("   Saved → outputs/eda_credit_scoring.png")

# ─────────────────────────────────────────────────────────
# 3. FEATURE ENGINEERING & PREPROCESSING
# ─────────────────────────────────────────────────────────
print("\n[INFO] Preprocessing …")

le = LabelEncoder()
df["employment_encoded"] = le.fit_transform(df["employment_status"])

# New features
df["income_per_loan"]     = df["income"] / (df["loan_amount"] + 1)
df["payment_score"]       = df["payment_history"] * (1 - df["debt_to_income"])
df["risk_index"]          = df["missed_payments"] * df["debt_to_income"]

FEATURES = [
    "age", "income", "loan_amount", "debt_to_income",
    "payment_history", "num_accounts", "credit_history_years",
    "missed_payments", "employment_encoded",
    "income_per_loan", "payment_score", "risk_index"
]
TARGET = "creditworthy"

X = df[FEATURES].values
y = df[TARGET].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"   Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ─────────────────────────────────────────────────────────
# 4. MODEL TRAINING & EVALUATION
# ─────────────────────────────────────────────────────────
print("\n[INFO] Training models …\n")

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree"      : DecisionTreeClassifier(max_depth=8, random_state=42),
    "Random Forest"      : RandomForestClassifier(n_estimators=200, max_depth=10,
                                                   random_state=42, n_jobs=-1),
    "Gradient Boosting"  : GradientBoostingClassifier(n_estimators=200, max_depth=5,
                                                       learning_rate=0.1, random_state=42),
}

results  = {}
cv_skf   = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print(f"{'Model':<25} {'Acc':>6} {'Prec':>7} {'Rec':>7} {'F1':>7} {'ROC-AUC':>9} {'CV-F1':>8}")
print("-" * 75)

for name, model in models.items():
    # Use scaled data for LR, raw for tree-based
    Xtr = X_train_sc if name == "Logistic Regression" else X_train
    Xte = X_test_sc  if name == "Logistic Regression" else X_test

    model.fit(Xtr, y_train)
    y_pred = model.predict(Xte)
    y_prob = model.predict_proba(Xte)[:, 1]

    acc  = (y_pred == y_test).mean()
    prec = float(classification_report(y_test, y_pred, output_dict=True)["weighted avg"]["precision"])
    rec  = float(classification_report(y_test, y_pred, output_dict=True)["weighted avg"]["recall"])
    f1   = f1_score(y_test, y_pred, average="weighted")
    auc  = roc_auc_score(y_test, y_prob)
    cv_f1 = cross_val_score(model, Xtr, y_train,
                            cv=cv_skf, scoring="f1_weighted").mean()

    results[name] = dict(model=model, y_pred=y_pred, y_prob=y_prob,
                         acc=acc, prec=prec, rec=rec, f1=f1, auc=auc, cv_f1=cv_f1)

    print(f"{name:<25} {acc:>6.3f} {prec:>7.3f} {rec:>7.3f} {f1:>7.3f} {auc:>9.4f} {cv_f1:>8.3f}")

# Best model by ROC-AUC
best_name  = max(results, key=lambda k: results[k]["auc"])
best_res   = results[best_name]
print(f"\n✔  Best model : {best_name}  (ROC-AUC = {best_res['auc']:.4f})")

# ─────────────────────────────────────────────────────────
# 5. DETAILED REPORT FOR BEST MODEL
# ─────────────────────────────────────────────────────────
print(f"\n[INFO] Detailed classification report — {best_name}")
print(classification_report(y_test, best_res["y_pred"],
                             target_names=["Bad Credit", "Good Credit"]))

# ─────────────────────────────────────────────────────────
# 6. VISUALISATIONS
# ─────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 11))
fig.suptitle(f"Credit Scoring — Model Evaluation ({best_name})",
             fontsize=15, fontweight="bold")

# ROC curves
ax = axes[0, 0]
for name, res in results.items():
    fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
    ax.plot(fpr, tpr, label=f"{name} (AUC={res['auc']:.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves — All Models"); ax.legend(fontsize=9)

# Confusion matrix
cm = confusion_matrix(y_test, best_res["y_pred"])
ConfusionMatrixDisplay(cm, display_labels=["Bad Credit", "Good Credit"]).plot(
    ax=axes[0, 1], colorbar=False, cmap="Blues")
axes[0, 1].set_title(f"Confusion Matrix — {best_name}")

# Feature importance (Random Forest or GB)
rf_model = results["Random Forest"]["model"]
importances = pd.Series(rf_model.feature_importances_, index=FEATURES).sort_values(ascending=True)
importances.plot(kind="barh", ax=axes[1, 0], color="steelblue", edgecolor="black")
axes[1, 0].set_title("Feature Importances (Random Forest)")
axes[1, 0].set_xlabel("Importance")

# Model comparison bar chart
model_names = list(results.keys())
aucs        = [results[n]["auc"] for n in model_names]
f1s         = [results[n]["f1"]  for n in model_names]
x = np.arange(len(model_names)); w = 0.35
axes[1, 1].bar(x - w/2, aucs, w, label="ROC-AUC", color="steelblue", edgecolor="black")
axes[1, 1].bar(x + w/2, f1s,  w, label="F1-Score", color="darkorange", edgecolor="black")
axes[1, 1].set_xticks(x)
axes[1, 1].set_xticklabels([n.replace(" ", "\n") for n in model_names], fontsize=9)
axes[1, 1].set_ylim(0.5, 1.0)
axes[1, 1].set_title("Model Comparison")
axes[1, 1].legend()

plt.tight_layout()
plt.savefig("outputs/model_evaluation_credit.png", dpi=150, bbox_inches="tight")
plt.close()
print("   Saved → outputs/model_evaluation_credit.png")

# ─────────────────────────────────────────────────────────
# 7. SAVE RESULTS
# ─────────────────────────────────────────────────────────
summary = pd.DataFrame([
    {
        "Model": n,
        "Accuracy": f"{r['acc']:.4f}",
        "Precision": f"{r['prec']:.4f}",
        "Recall": f"{r['rec']:.4f}",
        "F1-Score": f"{r['f1']:.4f}",
        "ROC-AUC": f"{r['auc']:.4f}",
        "CV-F1": f"{r['cv_f1']:.4f}",
    }
    for n, r in results.items()
])
summary.to_csv("outputs/credit_model_summary.csv", index=False)
print("   Saved → outputs/credit_model_summary.csv")

print("\n[DONE] Task 1 — Credit Scoring Model complete.")

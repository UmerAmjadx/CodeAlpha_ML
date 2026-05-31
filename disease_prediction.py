"""
============================================================
CodeAlpha Machine Learning Internship
TASK 4: Disease Prediction from Medical Data
============================================================
Objective : Predict the possibility of diseases based on
            patient medical data.
Approach  : SVM, Logistic Regression, Random Forest, XGBoost
Datasets  : Heart Disease & Diabetes (UCI ML Repository style)
Metrics   : Accuracy, Precision, Recall, F1-Score, ROC-AUC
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

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import (
    train_test_split, cross_val_score,
    StratifiedKFold, GridSearchCV
)
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, f1_score,
    ConfusionMatrixDisplay
)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import xgboost as xgb

warnings.filterwarnings("ignore")
os.makedirs("outputs", exist_ok=True)

# ─────────────────────────────────────────────────────────
# HELPER
# ─────────────────────────────────────────────────────────
def evaluate_models(models, X_train, X_test, y_train, y_test, scale=True):
    """Train & evaluate a dict of models. Returns results dict."""
    scaler = StandardScaler()
    Xtr_sc = scaler.fit_transform(X_train)
    Xte_sc = scaler.transform(X_test)
    skf    = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    print(f"\n{'Model':<28} {'Acc':>6} {'Prec':>7} {'Rec':>7} {'F1':>7} {'ROC-AUC':>9}")
    print("-" * 70)
    for name, model in models.items():
        needs_scale = name in {"Logistic Regression", "SVM", "KNN"}
        Xtr = Xtr_sc if needs_scale else X_train
        Xte = Xte_sc if needs_scale else X_test
        model.fit(Xtr, y_train)
        y_pred = model.predict(Xte)
        y_prob = model.predict_proba(Xte)[:, 1] if hasattr(model, "predict_proba") else \
                 model.decision_function(Xte)
        acc  = (y_pred == y_test).mean()
        rpt  = classification_report(y_test, y_pred, output_dict=True)
        prec = rpt["weighted avg"]["precision"]
        rec  = rpt["weighted avg"]["recall"]
        f1   = f1_score(y_test, y_pred, average="weighted")
        auc  = roc_auc_score(y_test, y_prob)
        results[name] = dict(model=model, y_pred=y_pred, y_prob=y_prob,
                             acc=acc, prec=prec, rec=rec, f1=f1, auc=auc,
                             scaler=scaler, scaled=needs_scale)
        print(f"{name:<28} {acc:>6.3f} {prec:>7.3f} {rec:>7.3f} {f1:>7.3f} {auc:>9.4f}")
    return results


def plot_results(results, y_test, dataset_name, feature_names=None):
    """Generate evaluation plots for a given dataset."""
    best_name = max(results, key=lambda k: results[k]["auc"])
    best_res  = results[best_name]

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle(f"Disease Prediction — {dataset_name} Dataset  |  Best: {best_name}",
                 fontsize=13, fontweight="bold")

    # ROC curves
    for name, res in results.items():
        fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
        axes[0, 0].plot(fpr, tpr, label=f"{name} ({res['auc']:.3f})")
    axes[0, 0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0, 0].set_title("ROC Curves"); axes[0, 0].set_xlabel("FPR"); axes[0, 0].set_ylabel("TPR")
    axes[0, 0].legend(fontsize=8)

    # Confusion matrix
    cm = confusion_matrix(y_test, best_res["y_pred"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0, 1])
    axes[0, 1].set_title(f"Confusion Matrix\n{best_name}")
    axes[0, 1].set_xlabel("Predicted"); axes[0, 1].set_ylabel("True")

    # Model comparison
    names = list(results.keys())
    aucs  = [results[n]["auc"] for n in names]
    f1s   = [results[n]["f1"]  for n in names]
    x = np.arange(len(names)); w = 0.35
    axes[1, 0].bar(x - w/2, aucs, w, label="ROC-AUC", color="steelblue", edgecolor="black")
    axes[1, 0].bar(x + w/2, f1s,  w, label="F1-Score", color="darkorange", edgecolor="black")
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels([n.replace(" ", "\n") for n in names], fontsize=8)
    axes[1, 0].set_ylim(0.5, 1.05); axes[1, 0].set_title("Model Comparison"); axes[1, 0].legend()

    # Feature importance (RF or XGB)
    rf_model = None
    for n in ["Random Forest", "XGBoost", "Gradient Boosting"]:
        if n in results and hasattr(results[n]["model"], "feature_importances_"):
            rf_model = results[n]["model"]; break
    if rf_model is not None and feature_names is not None:
        imp = pd.Series(rf_model.feature_importances_, index=feature_names).nlargest(15).sort_values()
        imp.plot(kind="barh", ax=axes[1, 1], color="steelblue", edgecolor="black")
        axes[1, 1].set_title("Top-15 Feature Importances")
        axes[1, 1].set_xlabel("Importance")
    else:
        axes[1, 1].axis("off")

    plt.tight_layout()
    fname = f"outputs/disease_prediction_{dataset_name.lower().replace(' ', '_')}.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Saved → {fname}")
    return best_name, best_res["auc"]


# ─────────────────────────────────────────────────────────────
# ═══════════════════ DATASET A: HEART DISEASE ════════════════
# ─────────────────────────────────────────────────────────────
print("=" * 60)
print("  TASK 4 — DISEASE PREDICTION FROM MEDICAL DATA")
print("=" * 60)

print("\n" + "─" * 60)
print("  DATASET A: Heart Disease (Cleveland-style, simulated)")
print("─" * 60)

np.random.seed(42)
N = 1025

age        = np.random.randint(29, 77, N)
sex        = np.random.choice([0, 1], N, p=[0.32, 0.68])
cp         = np.random.choice([0, 1, 2, 3], N)            # chest pain type
trestbps   = np.random.normal(131, 17, N).clip(94, 200)   # resting BP
chol       = np.random.normal(246, 51, N).clip(126, 564)  # serum cholesterol
fbs        = np.random.choice([0, 1], N, p=[0.85, 0.15])  # fasting BS > 120
restecg    = np.random.choice([0, 1, 2], N)
thalach    = np.random.normal(149, 22, N).clip(71, 202)   # max heart rate
exang      = np.random.choice([0, 1], N, p=[0.68, 0.32])  # exercise angina
oldpeak    = np.abs(np.random.normal(1.0, 1.2, N))        # ST depression
slope      = np.random.choice([0, 1, 2], N)
ca         = np.random.choice([0, 1, 2, 3], N)            # major vessels
thal       = np.random.choice([0, 1, 2, 3], N)

# Risk score for realistic labels
risk = (
    0.15 * (age / 77)
    + 0.10 * sex
    + 0.10 * (cp == 0).astype(float)
    - 0.15 * (thalach / 202)
    + 0.10 * exang
    + 0.10 * (oldpeak / 6.2)
    + 0.10 * (ca / 3)
    + 0.05 * fbs
    + 0.05 * (chol / 564)
    + 0.10 * (thal == 2).astype(float)
)
target_hd = (risk + np.random.normal(0, 0.08, N) > 0.35).astype(int)

heart_df = pd.DataFrame({
    "age": age, "sex": sex, "cp": cp,
    "trestbps": trestbps.astype(int), "chol": chol.astype(int),
    "fbs": fbs, "restecg": restecg,
    "thalach": thalach.astype(int), "exang": exang,
    "oldpeak": oldpeak.round(1), "slope": slope,
    "ca": ca, "thal": thal, "target": target_hd
})

print(f"\n✔  Shape : {heart_df.shape}")
print(f"   Disease prevalence : {heart_df['target'].mean()*100:.1f}%")
print(heart_df.describe().round(2))

X_hd = heart_df.drop("target", axis=1).values
y_hd = heart_df["target"].values
feat_hd = list(heart_df.drop("target", axis=1).columns)

X_tr, X_te, y_tr, y_te = train_test_split(
    X_hd, y_hd, test_size=0.20, random_state=42, stratify=y_hd
)

models_hd = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "SVM"                : SVC(kernel="rbf", C=5, gamma="scale",
                               probability=True, random_state=42),
    "Random Forest"      : RandomForestClassifier(n_estimators=200, max_depth=8,
                                                   random_state=42, n_jobs=-1),
    "XGBoost"            : xgb.XGBClassifier(n_estimators=200, max_depth=5,
                                              learning_rate=0.05, use_label_encoder=False,
                                              eval_metric="logloss", random_state=42,
                                              verbosity=0),
    "KNN"                : KNeighborsClassifier(n_neighbors=7),
}

print("\n[INFO] Training classifiers on Heart Disease dataset …")
results_hd = evaluate_models(models_hd, X_tr, X_te, y_tr, y_te)

best_hd, auc_hd = plot_results(results_hd, y_te, "Heart Disease", feat_hd)
print(f"\n   Best model: {best_hd}  (ROC-AUC = {auc_hd:.4f})")

best_res_hd = results_hd[best_hd]
print(f"\n   Detailed Report — Heart Disease ({best_hd}):")
print(classification_report(y_te, best_res_hd["y_pred"],
      target_names=["No Disease", "Disease"]))

# ─────────────────────────────────────────────────────────────
# ═══════════════════ DATASET B: DIABETES ═════════════════════
# ─────────────────────────────────────────────────────────────
print("\n" + "─" * 60)
print("  DATASET B: Diabetes (Pima Indian-style, simulated)")
print("─" * 60)

np.random.seed(99)
N2 = 768

pregnancies      = np.random.randint(0, 17, N2)
glucose          = np.random.normal(120, 31, N2).clip(44, 199)
blood_pressure   = np.random.normal(69, 19, N2).clip(24, 122)
skin_thickness   = np.random.normal(20, 16, N2).clip(0, 99)
insulin          = np.abs(np.random.normal(79, 115, N2)).clip(0, 846)
bmi              = np.random.normal(31.9, 7.9, N2).clip(18, 67)
dpf              = np.abs(np.random.normal(0.47, 0.33, N2))  # diabetes pedigree
age_d            = np.random.randint(21, 81, N2)

risk_d = (
    0.25 * (glucose / 200)
    + 0.20 * (bmi / 67)
    + 0.15 * (age_d / 80)
    + 0.15 * dpf
    + 0.10 * (pregnancies / 17)
    + 0.10 * (insulin / 846)
    + 0.05 * (blood_pressure / 122)
)
target_diab = (risk_d + np.random.normal(0, 0.07, N2) > 0.35).astype(int)

diab_df = pd.DataFrame({
    "Pregnancies": pregnancies, "Glucose": glucose.astype(int),
    "BloodPressure": blood_pressure.astype(int), "SkinThickness": skin_thickness.astype(int),
    "Insulin": insulin.astype(int), "BMI": bmi.round(1),
    "DiabetesPedigreeFunction": dpf.round(3), "Age": age_d, "Outcome": target_diab
})

print(f"\n✔  Shape : {diab_df.shape}")
print(f"   Diabetes prevalence : {diab_df['Outcome'].mean()*100:.1f}%")

X_db = diab_df.drop("Outcome", axis=1).values
y_db = diab_df["Outcome"].values
feat_db = list(diab_df.drop("Outcome", axis=1).columns)

X_tr2, X_te2, y_tr2, y_te2 = train_test_split(
    X_db, y_db, test_size=0.20, random_state=42, stratify=y_db
)

models_db = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "SVM"                : SVC(kernel="rbf", C=5, gamma="scale",
                               probability=True, random_state=42),
    "Random Forest"      : RandomForestClassifier(n_estimators=200, max_depth=8,
                                                   random_state=42, n_jobs=-1),
    "XGBoost"            : xgb.XGBClassifier(n_estimators=200, max_depth=5,
                                              learning_rate=0.05, use_label_encoder=False,
                                              eval_metric="logloss", random_state=42,
                                              verbosity=0),
    "KNN"                : KNeighborsClassifier(n_neighbors=7),
}

print("\n[INFO] Training classifiers on Diabetes dataset …")
results_db = evaluate_models(models_db, X_tr2, X_te2, y_tr2, y_te2)

best_db, auc_db = plot_results(results_db, y_te2, "Diabetes", feat_db)
print(f"\n   Best model: {best_db}  (ROC-AUC = {auc_db:.4f})")

best_res_db = results_db[best_db]
print(f"\n   Detailed Report — Diabetes ({best_db}):")
print(classification_report(y_te2, best_res_db["y_pred"],
      target_names=["No Diabetes", "Diabetes"]))

# ─────────────────────────────────────────────────────────────
# ═══════════════════ DATASET C: BREAST CANCER ════════════════
# ─────────────────────────────────────────────────────────────
print("\n" + "─" * 60)
print("  DATASET C: Breast Cancer (sklearn built-in — real data)")
print("─" * 60)

bc  = load_breast_cancer()
X_bc = bc.data;  y_bc = bc.target
feat_bc = list(bc.feature_names)

print(f"\n✔  Shape   : {X_bc.shape}")
print(f"   Classes  : {dict(zip(bc.target_names, np.bincount(y_bc)))}")

X_tr3, X_te3, y_tr3, y_te3 = train_test_split(
    X_bc, y_bc, test_size=0.20, random_state=42, stratify=y_bc
)

models_bc = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "SVM"                : SVC(kernel="rbf", C=10, gamma="scale",
                               probability=True, random_state=42),
    "Random Forest"      : RandomForestClassifier(n_estimators=200, max_depth=8,
                                                   random_state=42, n_jobs=-1),
    "XGBoost"            : xgb.XGBClassifier(n_estimators=200, max_depth=5,
                                              learning_rate=0.05, use_label_encoder=False,
                                              eval_metric="logloss", random_state=42,
                                              verbosity=0),
}

print("\n[INFO] Training classifiers on Breast Cancer dataset …")
results_bc = evaluate_models(models_bc, X_tr3, X_te3, y_tr3, y_te3)

best_bc, auc_bc = plot_results(results_bc, y_te3, "Breast Cancer", feat_bc)
print(f"\n   Best model: {best_bc}  (ROC-AUC = {auc_bc:.4f})")

best_res_bc = results_bc[best_bc]
print(f"\n   Detailed Report — Breast Cancer ({best_bc}):")
print(classification_report(y_te3, best_res_bc["y_pred"],
      target_names=list(bc.target_names)))

# ─────────────────────────────────────────────────────────
# OVERALL SUMMARY
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  OVERALL SUMMARY — DISEASE PREDICTION")
print("=" * 60)
summary_rows = []
for ds_name, ds_results, y_te_ds in [
    ("Heart Disease", results_hd, y_te),
    ("Diabetes",      results_db, y_te2),
    ("Breast Cancer", results_bc, y_te3),
]:
    for m_name, res in ds_results.items():
        summary_rows.append({
            "Dataset": ds_name, "Model": m_name,
            "Accuracy":  f"{res['acc']:.4f}",
            "Precision": f"{res['prec']:.4f}",
            "Recall":    f"{res['rec']:.4f}",
            "F1-Score":  f"{res['f1']:.4f}",
            "ROC-AUC":   f"{res['auc']:.4f}",
        })

summary_df = pd.DataFrame(summary_rows)
print(summary_df.to_string(index=False))
summary_df.to_csv("outputs/disease_prediction_summary.csv", index=False)
print("\n   Saved → outputs/disease_prediction_summary.csv")

print("\n[DONE] Task 4 — Disease Prediction complete.")

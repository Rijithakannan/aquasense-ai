"""
Trains two models on the water_quality_dataset.csv:
1. Classifier: Potable (safe) vs Not Potable  -> Logistic Regression + Random Forest (compare)
2. Regressor: Pollution Index (0-100)          -> Random Forest Regressor

Prints metrics + feature importance, and exports the trained model's
learned parameters as JSON so we can replicate the SAME model's
decision boundary inside a live JS demo widget (no black box).
"""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, r2_score, mean_absolute_error)

df = pd.read_csv("water_quality_dataset.csv")

feature_cols = ["pH", "Turbidity_NTU", "TDS_mgL", "Hardness_mgL", "Chloramines_mgL",
                 "Sulfate_mgL", "Conductivity_uScm", "Organic_Carbon_mgL", "Trihalomethanes_ugL"]

X = df[feature_cols].values
y_clf = df["Potable"].values
y_reg = df["Pollution_Index"].values

X_train, X_test, yclf_train, yclf_test, yreg_train, yreg_test = train_test_split(
    X, y_clf, y_reg, test_size=0.2, random_state=42, stratify=y_clf
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# --- Classification: Logistic Regression (interpretable, portable to JS) ---
log_reg = LogisticRegression(max_iter=1000)
log_reg.fit(X_train_s, yclf_train)
pred_lr = log_reg.predict(X_test_s)

print("=== Logistic Regression (Potability Classifier) ===")
print(f"Accuracy : {accuracy_score(yclf_test, pred_lr):.3f}")
print(f"Precision: {precision_score(yclf_test, pred_lr):.3f}")
print(f"Recall   : {recall_score(yclf_test, pred_lr):.3f}")
print(f"F1 Score : {f1_score(yclf_test, pred_lr):.3f}")
print("Confusion Matrix:\n", confusion_matrix(yclf_test, pred_lr))

# --- Classification: Random Forest (for comparison / feature importance) ---
rf_clf = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)
rf_clf.fit(X_train, yclf_train)
pred_rf = rf_clf.predict(X_test)
print("\n=== Random Forest (Potability Classifier) ===")
print(f"Accuracy : {accuracy_score(yclf_test, pred_rf):.3f}")
print(f"F1 Score : {f1_score(yclf_test, pred_rf):.3f}")

print("\nFeature Importance (Random Forest):")
importances = sorted(zip(feature_cols, rf_clf.feature_importances_), key=lambda x: -x[1])
for name, imp in importances:
    print(f"  {name:22s}: {imp:.3f}")

# --- Regression: Pollution Index ---
rf_reg = RandomForestRegressor(n_estimators=200, max_depth=6, random_state=42)
rf_reg.fit(X_train, yreg_train)
pred_reg = rf_reg.predict(X_test)
print("\n=== Random Forest Regressor (Pollution Index 0-100) ===")
print(f"R^2 Score: {r2_score(yreg_test, pred_reg):.3f}")
print(f"MAE      : {mean_absolute_error(yreg_test, pred_reg):.2f}")

# --- Export logistic regression weights for the live JS demo (transparent AI) ---
export = {
    "feature_order": feature_cols,
    "scaler_mean": scaler.mean_.tolist(),
    "scaler_scale": scaler.scale_.tolist(),
    "logreg_coef": log_reg.coef_[0].tolist(),
    "logreg_intercept": float(log_reg.intercept_[0]),
    "metrics": {
        "accuracy": round(float(accuracy_score(yclf_test, pred_lr)), 3),
        "precision": round(float(precision_score(yclf_test, pred_lr)), 3),
        "recall": round(float(recall_score(yclf_test, pred_lr)), 3),
        "f1": round(float(f1_score(yclf_test, pred_lr)), 3),
        "rf_accuracy": round(float(accuracy_score(yclf_test, pred_rf)), 3),
        "reg_r2": round(float(r2_score(yreg_test, pred_reg)), 3),
        "reg_mae": round(float(mean_absolute_error(yreg_test, pred_reg)), 2),
    },
    "feature_importance": {name: round(float(imp), 4) for name, imp in importances},
}

with open("model_export.json", "w") as f:
    json.dump(export, f, indent=2)

print("\nExported model weights -> model_export.json")

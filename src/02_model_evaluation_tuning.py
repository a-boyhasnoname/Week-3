# Step 2: Model Evaluation (Cross-Validation, Metrics, ROC-AUC) & Hyperparameter Tuning

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc
)

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_path = os.path.join(base_dir, "data", "employee_attrition_final.csv")
output_dir = os.path.join(base_dir, "outputs")
os.makedirs(output_dir, exist_ok=True)

df = pd.read_csv(data_path)
X = df.drop(columns=["Attrition_Encoded"])
y = df["Attrition_Encoded"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("--- Step 2: Model Evaluation & Hyperparameter Tuning ---\n")

# 1. 5-Fold Cross-Validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

base_models = {
    "Logistic Regression": LogisticRegression(random_state=42, max_iter=500),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

cv_results = []
for name, model in base_models.items():
    scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
    cv_results.append({
        "Model": name,
        "CV Mean Accuracy": round(scores.mean(), 4),
        "CV Std": round(scores.std(), 4)
    })
    print(f"{name} 5-Fold CV Accuracy: {scores.mean():.4f} (+/- {scores.std():.4f})")

# 2. Hyperparameter Tuning with GridSearchCV
print("\nRunning GridSearchCV for Random Forest...")
rf_params = {
    "n_estimators": [50, 100, 150],
    "max_depth": [3, 5, 8],
    "min_samples_split": [2, 5]
}
rf_grid = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid=rf_params,
    cv=5,
    scoring="f1"
)
rf_grid.fit(X_train, y_train)
print(f"Best Random Forest Params: {rf_grid.best_params_}")
print(f"Best CV F1-Score: {rf_grid.best_score_:.4f}")

print("\nRunning GridSearchCV for Logistic Regression...")
lr_params = {
    "C": [0.01, 0.1, 1.0, 10.0],
    "class_weight": [None, "balanced"]
}
lr_grid = GridSearchCV(
    LogisticRegression(random_state=42, max_iter=500),
    param_grid=lr_params,
    cv=5,
    scoring="f1"
)
lr_grid.fit(X_train, y_train)
print(f"Best Logistic Regression Params: {lr_grid.best_params_}")
print(f"Best CV F1-Score: {lr_grid.best_score_:.4f}")

# 3. Evaluate Tuned Models on Test Set
tuned_models = {
    "Tuned Logistic Regression": lr_grid.best_estimator_,
    "Tuned Random Forest": rf_grid.best_estimator_
}

eval_rows = []
fig_cm, axes_cm = plt.subplots(1, 2, figsize=(10, 4))
fig_roc, ax_roc = plt.subplots(figsize=(7, 5))

for idx, (name, model) in enumerate(tuned_models.items()):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    eval_rows.append({
        "Model": name,
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1-Score": round(f1, 4),
        "ROC-AUC": round(roc_auc, 4)
    })

    print(f"\n{name} Test Set Results:")
    print(f"  Accuracy:  {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall:    {rec:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    print(f"  ROC-AUC:   {roc_auc:.4f}")

    # Confusion Matrix plot
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes_cm[idx], cbar=False)
    axes_cm[idx].set_title(f"{name}\nConfusion Matrix")
    axes_cm[idx].set_xlabel("Predicted")
    axes_cm[idx].set_ylabel("Actual")

    # ROC Curve plot
    ax_roc.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.2f})")

fig_cm.tight_layout()
fig_cm.savefig(os.path.join(output_dir, "04_tuned_confusion_matrices.png"), dpi=150)
plt.close(fig_cm)
print("\nSaved: 04_tuned_confusion_matrices.png")

ax_roc.plot([0, 1], [0, 1], "k--", label="Random Chance")
ax_roc.set_xlabel("False Positive Rate")
ax_roc.set_ylabel("True Positive Rate")
ax_roc.set_title("ROC-AUC Curves (Tuned Models)")
ax_roc.legend(loc="lower right")
fig_roc.tight_layout()
fig_roc.savefig(os.path.join(output_dir, "05_tuned_roc_curves.png"), dpi=150)
plt.close(fig_roc)
print("Saved: 05_tuned_roc_curves.png")

eval_df = pd.DataFrame(eval_rows)
eval_df.to_csv(os.path.join(output_dir, "evaluation_metrics.csv"), index=False)
pd.DataFrame(cv_results).to_csv(os.path.join(output_dir, "cv_metrics.csv"), index=False)

print("\n--- Tuned Model Evaluation Summary ---")
print(eval_df)

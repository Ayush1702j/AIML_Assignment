"""
CardioGuard AI - Scikit-Learn vs. Pure From-Scratch Comparative Benchmark
Rigorous mathematical validation and head-to-head empirical comparison
across all 7 Machine Learning Algorithms on the Holdout Test Set (N=61).
"""

import os
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# 1. Scikit-Learn Official Models
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

# 2. From-Scratch Pure NumPy Models
from models_from_scratch import (
    ScratchLogisticRegression,
    ScratchGaussianNB,
    ScratchKNN,
    ScratchDecisionTree,
    ScratchSVM,
    ScratchRandomForest,
    ScratchGradientBoosting
)

DIR = r"C:\Users\ayush\.gemini\antigravity\scratch\ai_practical_exam"
FIG_DIR = os.path.join(DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

print("="*85)
print("HEAD-TO-HEAD BENCHMARK: SCIKIT-LEARN vs. FROM-SCRATCH (PURE NUMPY)")
print("="*85)

# Load data and preprocessors
df = pd.read_csv(os.path.join(DIR, "heart_disease_preprocessed.csv"))
X = df.drop(columns=['target'])
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
scaler = joblib.load(os.path.join(DIR, "scaler.joblib"))

continuous_cols = ["age", "trestbps", "chol", "thalach", "oldpeak"]
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()
X_train_scaled[continuous_cols] = scaler.transform(X_train[continuous_cols])
X_test_scaled[continuous_cols] = scaler.transform(X_test[continuous_cols])

X_tr = X_train_scaled.values
X_te = X_test_scaled.values
y_tr = y_train.values
y_te = y_test.values

# Algorithm Pairs
algorithm_pairs = [
    {
        "name": "Logistic Regression",
        "family": "Linear Models",
        "sklearn": LogisticRegression(random_state=42, max_iter=1000),
        "scratch": ScratchLogisticRegression(learning_rate=0.1, n_iters=1500, l2_reg=0.01)
    },
    {
        "name": "Naive Bayes",
        "family": "Probabilistic Models",
        "sklearn": GaussianNB(),
        "scratch": ScratchGaussianNB()
    },
    {
        "name": "KNN (k=7)",
        "family": "Distance-Based",
        "sklearn": KNeighborsClassifier(n_neighbors=7),
        "scratch": ScratchKNN(k=7)
    },
    {
        "name": "Decision Tree",
        "family": "Tree-Based",
        "sklearn": DecisionTreeClassifier(max_depth=4, random_state=42),
        "scratch": ScratchDecisionTree(max_depth=4, random_state=42)
    },
    {
        "name": "SVM (RBF / Linear)",
        "family": "Kernel / Margin",
        "sklearn": SVC(kernel='rbf', probability=True, random_state=42),
        "scratch": ScratchSVM(learning_rate=0.01, lambda_param=0.01, n_iters=1000)
    },
    {
        "name": "Random Forest",
        "family": "Ensemble (Bagging)",
        "sklearn": RandomForestClassifier(n_estimators=150, max_depth=3, min_samples_leaf=2, min_samples_split=2, random_state=42),
        "scratch": ScratchRandomForest(n_estimators=100, max_depth=3, random_state=42)
    },
    {
        "name": "Gradient Boosting",
        "family": "Ensemble (Boosting)",
        "sklearn": GradientBoostingClassifier(n_estimators=100, learning_rate=0.08, max_depth=3, random_state=42),
        "scratch": ScratchGradientBoosting(n_estimators=60, learning_rate=0.08, max_depth=3, random_state=42)
    }
]

comparison_results = []
scratch_models_dict = {}

for pair in algorithm_pairs:
    name = pair["name"]
    family = pair["family"]
    m_sk = pair["sklearn"]
    m_sc = pair["scratch"]

    # 1. Fit & Evaluate Scikit-Learn
    t0_sk = time.time()
    m_sk.fit(X_tr, y_tr)
    fit_time_sk = round((time.time() - t0_sk) * 1000, 2)
    pred_sk = m_sk.predict(X_te)
    prob_sk = m_sk.predict_proba(X_te)[:, 1] if hasattr(m_sk, "predict_proba") else pred_sk

    acc_sk = accuracy_score(y_te, pred_sk) * 100
    rec_sk = recall_score(y_te, pred_sk, zero_division=0) * 100
    prec_sk = precision_score(y_te, pred_sk, zero_division=0) * 100
    f1_sk = f1_score(y_te, pred_sk, zero_division=0) * 100
    auc_sk = roc_auc_score(y_te, prob_sk)

    # 2. Fit & Evaluate From-Scratch
    t0_sc = time.time()
    m_sc.fit(X_tr, y_tr)
    fit_time_sc = round((time.time() - t0_sc) * 1000, 2)
    pred_sc = m_sc.predict(X_te)
    prob_sc = m_sc.predict_proba(X_te)[:, 1] if hasattr(m_sc, "predict_proba") else pred_sc

    acc_sc = accuracy_score(y_te, pred_sc) * 100
    rec_sc = recall_score(y_te, pred_sc, zero_division=0) * 100
    prec_sc = precision_score(y_te, pred_sc, zero_division=0) * 100
    f1_sc = f1_score(y_te, pred_sc, zero_division=0) * 100
    auc_sc = roc_auc_score(y_te, prob_sc)

    # 3. Decision Agreement / Concordance between Sklearn and Scratch
    concordance = np.mean(pred_sk == pred_sc) * 100

    scratch_models_dict[name] = m_sc

    comparison_results.append({
        "Algorithm": name,
        "Family": family,
        "Sklearn Acc (%)": round(acc_sk, 2),
        "Scratch Acc (%)": round(acc_sc, 2),
        "Acc Delta (%)": round(acc_sc - acc_sk, 2),
        "Sklearn Recall (%)": round(rec_sk, 2),
        "Scratch Recall (%)": round(rec_sc, 2),
        "Sklearn Precision (%)": round(prec_sk, 2),
        "Scratch Precision (%)": round(prec_sc, 2),
        "Sklearn F1 (%)": round(f1_sk, 2),
        "Scratch F1 (%)": round(f1_sc, 2),
        "Sklearn ROC-AUC": round(auc_sk, 4),
        "Scratch ROC-AUC": round(auc_sc, 4),
        "Prediction Concordance (%)": round(concordance, 2),
        "Sklearn Fit (ms)": fit_time_sk,
        "Scratch Fit (ms)": fit_time_sc
    })

    print(f"[✓] {name:<20} | Sklearn: {acc_sk:.1f}% vs Scratch: {acc_sc:.1f}% | Concordance: {concordance:.1f}%")

comp_df = pd.DataFrame(comparison_results)

# Save Comparison CSV
comp_df.to_csv(os.path.join(DIR, "scratch_vs_sklearn_benchmark.csv"), index=False)
print("\nSaved comparison CSV to: scratch_vs_sklearn_benchmark.csv")

# Save Serialized Scratch Models Bundle
joblib.dump(scratch_models_dict, os.path.join(DIR, "scratch_models.joblib"))
print("Saved serialized scratch models to: scratch_models.joblib")

# Print clean comparison table
print("\n" + "="*85)
print("HEAD-TO-HEAD COMPARISON TABLE:")
print("="*85)
print(comp_df[["Algorithm", "Sklearn Acc (%)", "Scratch Acc (%)", "Acc Delta (%)", "Sklearn Recall (%)", "Scratch Recall (%)", "Sklearn ROC-AUC", "Scratch ROC-AUC", "Prediction Concordance (%)"]].to_string(index=False))

# Visualization 11: Side-by-Side Accuracy and ROC-AUC Comparison
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

x = np.arange(len(comp_df))
width = 0.35

# Chart 1: Accuracy Comparison
rects1 = ax1.bar(x - width/2, comp_df["Sklearn Acc (%)"], width, label='Scikit-Learn (Library)', color='#3b82f6', edgecolor='black', alpha=0.9)
rects2 = ax1.bar(x + width/2, comp_df["Scratch Acc (%)"], width, label='From-Scratch (Pure NumPy)', color='#10b981', edgecolor='black', alpha=0.9)

ax1.set_ylabel('Accuracy (%)', fontsize=12)
ax1.set_title('Classification Accuracy: Scikit-Learn vs. From-Scratch', weight='bold', fontsize=12)
ax1.set_xticks(x)
ax1.set_xticklabels(comp_df["Algorithm"], rotation=30, ha='right', fontsize=9.5)
ax1.set_ylim(40, 105)
ax1.legend(loc='lower right')
ax1.grid(axis='y', linestyle='--', alpha=0.7)

for rect in rects1:
    h = rect.get_height()
    ax1.annotate(f'{h:.1f}%', xy=(rect.get_x() + rect.get_width()/2, h), xytext=(0, 3),
                 textcoords="offset points", ha='center', va='bottom', fontsize=8)
for rect in rects2:
    h = rect.get_height()
    ax1.annotate(f'{h:.1f}%', xy=(rect.get_x() + rect.get_width()/2, h), xytext=(0, 3),
                 textcoords="offset points", ha='center', va='bottom', fontsize=8, weight='bold')

# Chart 2: ROC-AUC Comparison
rects3 = ax2.bar(x - width/2, comp_df["Sklearn ROC-AUC"], width, label='Scikit-Learn', color='#6366f1', edgecolor='black', alpha=0.9)
rects4 = ax2.bar(x + width/2, comp_df["Scratch ROC-AUC"], width, label='From-Scratch', color='#14b8a6', edgecolor='black', alpha=0.9)

ax2.set_ylabel('ROC-AUC Score', fontsize=12)
ax2.set_title('Discriminative Capacity (ROC-AUC): Library vs. Scratch', weight='bold', fontsize=12)
ax2.set_xticks(x)
ax2.set_xticklabels(comp_df["Algorithm"], rotation=30, ha='right', fontsize=9.5)
ax2.set_ylim(0.7, 1.05)
ax2.legend(loc='lower right')
ax2.grid(axis='y', linestyle='--', alpha=0.7)

for rect in rects3:
    h = rect.get_height()
    ax2.annotate(f'{h:.3f}', xy=(rect.get_x() + rect.get_width()/2, h), xytext=(0, 3),
                 textcoords="offset points", ha='center', va='bottom', fontsize=8)
for rect in rects4:
    h = rect.get_height()
    ax2.annotate(f'{h:.3f}', xy=(rect.get_x() + rect.get_width()/2, h), xytext=(0, 3),
                 textcoords="offset points", ha='center', va='bottom', fontsize=8, weight='bold')

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "11_scratch_vs_sklearn_comparison.png"), dpi=300)
plt.close()
print(f"Saved figure: {os.path.join(FIG_DIR, '11_scratch_vs_sklearn_comparison.png')}")

# Save JSON Summary
summary_dict = {
    "project": "CardioGuard AI",
    "evaluation": "Scikit-Learn vs. Pure NumPy From-Scratch Comparison",
    "test_samples": len(y_te),
    "records": comp_df.to_dict(orient="records")
}
with open(os.path.join(DIR, "scratch_vs_sklearn_summary.json"), "w") as f:
    json.dump(summary_dict, f, indent=4)
print("Saved summary JSON: scratch_vs_sklearn_summary.json")

print("\nBenchmark completed successfully!")

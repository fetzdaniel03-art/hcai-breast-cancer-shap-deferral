"""
Explaining and Deferring: Interpretable vs. Black-Box Models with SHAP
and Human Oversight on Breast Cancer Diagnosis.

Reproducible pipeline for the HCAI Master's Course Lab Project.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for clean file export
import matplotlib.pyplot as plt
import shap
from scipy.stats import spearmanr

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main():
    # =========================================================================
    # 1. Load Data & Stratified Train/Test Split
    # =========================================================================
    data = load_breast_cancer(as_frame=True)
    X, y = data.data, data.target  # 0 = malignant, 1 = benign

    print("=== Dataset Summary ===")
    print(f"Shape: {X.shape}")
    print(f"Class distribution (0=malignant, 1=benign):\n{y.value_counts().to_dict()}\n")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # =========================================================================
    # 2. Train Models & Evaluate Predictive Performance
    # =========================================================================
    lr_pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    lr_pipe.fit(X_train, y_train)
    y_pred_lr = lr_pipe.predict(X_test)

    rf = RandomForestClassifier(n_estimators=300, random_state=42)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)

    print("=== Held-Out Test Set Performance ===")
    print(f"Logistic Regression accuracy: {accuracy_score(y_test, y_pred_lr):.4f}")
    print(classification_report(y_test, y_pred_lr, target_names=["malignant", "benign"]))

    print(f"Random Forest accuracy:       {accuracy_score(y_test, y_pred_rf):.4f}")
    print(classification_report(y_test, y_pred_rf, target_names=["malignant", "benign"]))

    # Save Confusion Matrices
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred_lr, display_labels=["malignant", "benign"], ax=axes[0]
    )
    axes[0].set_title("Logistic regression")
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred_rf, display_labels=["malignant", "benign"], ax=axes[1]
    )
    axes[1].set_title("Random forest")
    plt.tight_layout()
    plt.savefig("confusion_matrices.png", dpi=300)
    plt.close()

    # 5-Fold Stratified Cross-Validation
    print("=== 5-Fold Stratified Cross-Validation ===")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for name, model in [("Logistic regression", lr_pipe), ("Random forest", rf)]:
        scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
        print(f"{name}: {scores.mean():.3f} +/- {scores.std():.3f}")
    print()

    # =========================================================================
    # 3. Global & Local SHAP Explanations
    # =========================================================================
    scaler = lr_pipe.named_steps["standardscaler"]
    lr = lr_pipe.named_steps["logisticregression"]
    X_train_s = pd.DataFrame(scaler.transform(X_train), columns=X.columns)
    X_test_s = pd.DataFrame(scaler.transform(X_test), columns=X.columns)

    # LinearExplainer (log-odds) & TreeExplainer (probability for class 1 = benign)
    sv_lr = shap.LinearExplainer(lr, X_train_s)(X_test_s)
    sv_rf = shap.TreeExplainer(rf)(X_test)[:, :, 1]

    # Beeswarm plot - Logistic Regression
    plt.figure(figsize=(8, 6))
    shap.plots.beeswarm(sv_lr, max_display=10, show=False)
    plt.title("Logistic regression (SHAP in log-odds)")
    plt.tight_layout()
    plt.savefig("shap_logistic_regression.png", dpi=300)
    plt.close()

    # Beeswarm plot - Random Forest
    plt.figure(figsize=(8, 6))
    shap.plots.beeswarm(sv_rf, max_display=10, show=False)
    plt.title("Random forest (SHAP in probabilities)")
    plt.tight_layout()
    plt.savefig("shap_random_forest.png", dpi=300)
    plt.close()

    # Normalized Feature Importance & Rank Agreement
    imp_lr = pd.Series(np.abs(sv_lr.values).mean(axis=0), index=X.columns)
    imp_rf = pd.Series(np.abs(sv_rf.values).mean(axis=0), index=X.columns)
    imp = pd.DataFrame({
        "Logistic regression": imp_lr / imp_lr.sum() * 100,
        "Random forest": imp_rf / imp_rf.sum() * 100,
    })

    top_features = imp.mean(axis=1).nlargest(10).index
    plt.figure(figsize=(8, 5))
    imp.loc[top_features][::-1].plot.barh(ax=plt.gca())
    plt.xlabel("Importance (% of the total of the model)")
    plt.title("10 most important features, comparison among models")
    plt.tight_layout()
    plt.savefig("feature_importance_comparison.png", dpi=300)
    plt.close()

    rho, p_val = spearmanr(imp_lr, imp_rf)
    overlap = set(imp_lr.nlargest(10).index) & set(imp_rf.nlargest(10).index)
    print("=== SHAP Feature Ranking Agreement ===")
    print(f"Spearman correlation between rankings: {rho:.2f} (p={p_val:.3g})")
    print(f"Common features in top 10: {len(overlap)} -> {sorted(overlap)}\n")

    # Local Waterfall Plots (Logistic Regression on 4 test cases)
    print("=== Local SHAP Explanations (Logistic Regression) ===")
    proba_lr = lr_pipe.predict_proba(X_test)[:, 1]
    proba_rf = rf.predict_proba(X_test)[:, 1]
    yt = y_test.values

    cases = [
        ("high_confidence", int(np.argmax(np.abs(proba_lr - 0.5)))),
        ("low_confidence", int(np.argmin(np.abs(proba_lr - 0.5)))),
    ]
    false_alarms = np.where((y_pred_lr == 0) & (yt == 1))[0]     # benign -> malignant
    false_negatives = np.where((y_pred_lr == 1) & (yt == 0))[0]  # malignant -> benign
    if len(false_alarms) > 0:
        cases.append(("false_positive", int(false_alarms[0])))
    if len(false_negatives) > 0:
        cases.append(("false_negative", int(false_negatives[0])))

    for case_name, idx in cases:
        print(
            f"Patient {case_name}: LR prob. benign = {proba_lr[idx]:.2f} "
            f"(RF prob. benign = {proba_rf[idx]:.2f}), "
            f"true = {yt[idx]}, LR predicted = {y_pred_lr[idx]}"
        )
        plt.figure()
        shap.plots.waterfall(sv_lr[idx], max_display=8, show=False)
        plt.tight_layout()
        plt.savefig(f"waterfall_{case_name}.png", dpi=300, bbox_inches="tight")
        plt.close()
    print()

    # =========================================================================
    # 4. Human Oversight: Confidence-Based Deferral Policy (5-Fold CV)
    # =========================================================================
    print("=== Confidence-Based Deferral Policy (5-Fold CV) ===")
    thresholds = np.arange(0.50, 1.00, 0.01)
    deferral_results = {}

    plt.figure(figsize=(7, 5))
    for name, model in [("Logistic regression", lr_pipe), ("Random forest", rf)]:
        p_cv = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
        pred_cv = (p_cv >= 0.5).astype(int)
        conf = np.maximum(p_cv, 1 - p_cv)

        cov_list, acc_list, fn_list, valid_t = [], [], [], []
        for t in thresholds:
            decided = conf >= t
            if decided.sum() == 0:
                continue
            valid_t.append(t)
            cov_list.append(decided.mean())
            acc_list.append((pred_cv[decided] == y.values[decided]).mean())
            fn_list.append(((pred_cv == 1) & (y.values == 0) & decided).sum())

        deferral_results[name] = (
            np.array(valid_t),
            np.array(cov_list),
            np.array(acc_list),
            np.array(fn_list),
        )
        plt.plot(cov_list, acc_list, label=name)

    plt.xlabel("Coverage (amount of cases classified by the model)")
    plt.ylabel("Accuracy on cases classified by the model")
    plt.title("Accuracy vs coverage (cross-validation)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("accuracy_vs_coverage.png", dpi=300)
    plt.close()

    for name, (t_arr, cov_arr, acc_arr, fn_arr) in deferral_results.items():
        print(f"\n{name}:")
        for target_t in [0.50, 0.80, 0.90, 0.95]:
            i = int(np.argmin(np.abs(t_arr - target_t)))
            deferred_count = (1 - cov_arr[i]) * len(y)
            print(
                f"  threshold {target_t:.2f}: coverage {cov_arr[i]:.1%}, "
                f"accuracy {acc_arr[i]:.1%}, cases to clinician {deferred_count:.0f}, "
                f"undetected malignant cases {fn_arr[i]}"
            )

    print("\nAll figures generated and saved successfully in the current directory!")


if __name__ == "__main__":
    main()


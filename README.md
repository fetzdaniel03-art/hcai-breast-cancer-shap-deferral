# Explaining and Deferring: Interpretable vs. Black-Box Models with SHAP and Human Oversight on Breast Cancer Diagnosis

**Author:** Daniel Fetz (Student ID: 2026192682)  
**Course:** Human-Centered AI (HCAI) — Master's Course Lab Project

---

## Overview

This repository contains the reproducible code for an empirical study on the **Wisconsin Diagnostic Breast Cancer (WDBC)** dataset (569 patients, 30 numerical features). The project investigates two core pillars of Human-Centered AI (**transparency/explainability** and **human oversight**) by:

1. **Comparing Predictive Performance:** Evaluating an inherently interpretable model (**Logistic Regression** with standardized features) against a complex ensemble model (**Random Forest**, 300 trees) on a stratified 80/20 train-test split (`seed=42`) and 5-fold stratified cross-validation (`seed=42`).
2. **Global and Local SHAP Explanations:** Comparing feature rankings between `LinearExplainer` (log-odds) and `TreeExplainer` (probability) via Spearman's rank correlation ($\rho = 0.73$) and top-10 feature overlap, alongside local SHAP waterfall plots for individual test patients (high confidence, low confidence, false positive, and high-confidence false negative).
3. **Confidence-Based Human Oversight (Deferral):** Evaluating an abstention policy across confidence thresholds $t \in [0.50, 0.99]$ in 5-fold cross-validation, analyzing the trade-off between coverage, accuracy on decided cases, and undetected malignant cases.

---

## Repository Structure

```text
hcai-breast-cancer-shap-deferral/
├── analysis.py              # Main reproducible script (models, SHAP, deferral, plots)
├── requirements.txt         # Python dependencies
└── README.md                # Project documentation and reproduction guide

# Experiment Log

This file documents the experiments, decisions, and model development iterations performed during the project.

## Experiment 01 – Baseline Random Forest

**Date:** December 1, 2026

### Objective
Establish an initial machine learning baseline for credit card fraud detection.

### Features Used
- `amt`
- `city_pop`
- `state`

### Data Preprocessing
- One-Hot Encoding for `state`
- Numerical features passed through without scaling
- Train-test split: 80/20
- Stratified split to preserve class distribution

### Model Configuration
- Algorithm: Random Forest Classifier
- Number of estimators: 100
- Class weighting: Balanced
- Random state: 42

### Results

| Metric | Result |
|---|---:|
| Accuracy | 0.93 |
| Fraud Precision | 0.69 |
| Fraud Recall | 0.80 |
| Fraud F1-Score | 0.74 |
| ROC-AUC | 0.9487 |

### Observations
- The model correctly identified 297 out of 369 fraudulent transactions.
- 72 fraudulent transactions were missed.
- 132 legitimate transactions were incorrectly classified as fraudulent.
- The ROC-AUC score indicates strong class discrimination.

### Decision
Keep this model as the baseline for future experiments.

### Potential Improvements
- Investigate additional features.
- Perform feature engineering.
- Experiment with XGBoost.
- Optimize the classification threshold.
- Compare different strategies for handling class imbalance.
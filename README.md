# Cost-Sensitive Machine Learning for Imbalanced Classification

> A comprehensive framework that assigns asymmetric misclassification costs to improve minority class detection across finance, business, and healthcare domains.

**Amrita Vishwa Vidyapeetham — Amrita School of Computing**  
Team: Padmapriya R · Kavya SV · Dhivyalakshmi M · Saran Karthik

---

## Table of Contents

- [Overview](#overview)
- [Problem Statement](#problem-statement)
- [Novelty](#novelty)
- [Datasets](#datasets)
- [Project Structure](#project-structure)
- [Preprocessing Pipeline](#preprocessing-pipeline)
- [Methodology](#methodology)
- [Models Used](#models-used)
- [Results](#results)
- [Key Findings](#key-findings)
- [Installation](#installation)
- [How to Run](#how-to-run)
- [Requirements](#requirements)
- [References](#references)

---

## Overview

Traditional machine learning classifiers tend to be biased toward the majority class in imbalanced datasets, resulting in poor detection of minority class instances — which are often the most critical in real-world applications such as fraud detection, medical diagnosis, and customer targeting.

This project proposes a **cost-sensitive machine learning framework** that:
- Assigns different misclassification penalties to different classes
- Incorporates adaptive cost adjustment during model training
- Introduces a novel evaluation metric — the **Asymmetric Cost-Penalty Score (ACPS)**
- Applies cost-based threshold optimization to align predictions with real-world objectives

---

## Problem Statement

In imbalanced datasets, conventional classifiers:
- Achieve high overall accuracy but fail on the minority class
- Treat all misclassification errors equally, despite asymmetric real-world costs
- Are poorly evaluated by accuracy alone, which can be misleading

Techniques like SMOTE and undersampling have limitations (overfitting, information loss). This work addresses these gaps through **dynamic, cost-sensitive learning**.

---

## Novelty

- **Asymmetric Cost-Penalty Score (ACPS):** A novel evaluation metric combining cost minimization, predictive performance, and calibration into a single measure.
- **Cost-based threshold optimization:** Determines optimal decision boundaries to minimize total misclassification cost.
- **Multi-level imbalance handling:** Integrates cost sensitivity at the model training, evaluation, and decision-making stages simultaneously.

---

## Datasets

| # | Dataset | Domain | Instances | Class Distribution | Target |
|---|---------|--------|-----------|--------------------|--------|
| 1 | Credit Card Fraud Detection | Finance | 284,807 | Normal: 284,315 · Fraud: 492 (0.17%) | `Class` (0/1) |
| 2 | Bank Marketing | Business | 45,211 | No: 88% · Yes: 12% | `y` (0/1) |
| 3 | Heart Disease Prediction | Healthcare | 918 | No Disease: 44.66% · Disease: 55.34% | `HeartDisease` (0/1) |

**Sources:**
- Dataset 1 & 3: [Kaggle](https://www.kaggle.com)
- Dataset 2: [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/index.php)

---

## Project Structure

```
├── data/
│   ├── creditcard.csv
│   ├── bank-marketing.csv
│   └── heart.csv
├── notebooks/
│   ├── 01_credit_card_fraud.ipynb
│   ├── 02_bank_marketing.ipynb
│   └── 03_heart_disease.ipynb
├── src/
│   ├── preprocessing.py
│   ├── models.py
│   ├── evaluation.py
│   └── threshold_tuning.py
├── results/
│   ├── figures/
│   └── metrics/
├── requirements.txt
└── README.md
```

---

## Preprocessing Pipeline

### Dataset 1 — Credit Card Fraud Detection

| Step | Description |
|------|-------------|
| 1 | Load dataset · All features numerical (V1–V28, Time, Amount) · Target: `Class` |
| 2 | Check missing values → None found · No imputation required |
| 3 | Apply `StandardScaler` to `Time` and `Amount` only (V1–V28 already PCA-scaled) |
| 4 | Stratified train/test split to preserve 578:1 imbalance ratio |
| 5 | Dataset ready · No encoding needed |

### Dataset 2 — Bank Marketing

| Step | Description |
|------|-------------|
| 1 | Load dataset · Convert target `y`: `"yes"→1`, `"no"→0` |
| 2 | Check missing values → Dataset clean · No major handling required |
| 3 | Label encode categorical features: `job`, `marital`, `education`, `contact` |
| 4 | Apply `StandardScaler` to all numerical and encoded features |
| 5 | Stratified train/test split to maintain 88:12 class ratio |
| 6 | Dataset ready · All features properly transformed |

### Dataset 3 — Heart Disease Prediction

| Step | Description |
|------|-------------|
| 1 | Load dataset · Target `HeartDisease`: 0 = no disease, 1 = disease |
| 2 | Check missing values → No significant missing data found |
| 3 | Label encode: `Sex`, `ChestPainType`, `RestingECG`, `ExerciseAngina`, `ST_Slope` |
| 4 | Apply `StandardScaler` to all features |
| 5 | Stratified train/test split to preserve class balance |
| 6 | Dataset verified and ready for cost-sensitive model training |

---

## Methodology

The system adapts its strategy per dataset based on imbalance severity and domain requirements:

**Dataset 1 (Extreme Imbalance ~0.17%)**
- Baseline Logistic Regression → Weighted Logistic Regression → SMOTE → Cost-Sensitive Random Forest → Threshold Tuning

**Dataset 2 (Moderate Imbalance ~12%)**
- Baseline LR → Balanced LR → SMOTE → Cost-Sensitive Gradient Boosting → EasyEnsemble

**Dataset 3 (Moderate, High-Risk Domain)**
- Baseline LR → Balanced LR → Cost-Sensitive SVM → SMOTE + Random Forest → Cost-Sensitive Gradient Boosting

---

## Models Used

| Model | Purpose |
|-------|---------|
| Logistic Regression (Baseline) | Reference performance without imbalance handling |
| Weighted Logistic Regression | `class_weight='balanced'` to prioritize minority class |
| SMOTE + Logistic Regression | Synthetic oversampling of minority class |
| Cost-Sensitive Random Forest | Custom class weights with high FN penalty |
| Cost-Sensitive Gradient Boosting | Sample-weighted boosting for business cost optimization |
| Cost-Sensitive SVM | Higher penalties for false negatives in clinical settings |
| SMOTE + Random Forest | Oversampling combined with ensemble robustness |
| EasyEnsemble | Ensemble on balanced data subsets |
| Threshold-Tuned Random Forest | Decision threshold optimized for minimum total cost |

---

## Results

### Dataset 1 — Credit Card Fraud Detection

| Model | Precision | Recall | F1-Score | Total Cost |
|-------|-----------|--------|----------|------------|
| Baseline LR | — | 0.6429 | — | $17,513 |
| Weighted LR | 0.0609 | 0.9184 | — | High FP |
| Cost-Sensitive RF | 0.9615 | — | 0.8523 | $11,503 |
| **Threshold-Tuned RF** | — | **0.8980** | — | **$5,041** ✓ |

### Dataset 2 — Bank Marketing

| Model | Recall | F1-Score | ROC-AUC | Total Cost |
|-------|--------|----------|---------|------------|
| Baseline LR | 0.2259 | — | — | $41,765 |
| Balanced LR | 0.8015 | — | — | Reduced |
| **Cost-Sensitive GB** | **0.9168** | — | **0.9240** | **$12,270** ✓ |

### Dataset 3 — Heart Disease Prediction

| Model | Recall | F1-Score | ROC-AUC | PR-AUC |
|-------|--------|----------|---------|--------|
| Baseline LR | 0.9314 | 0.8879 | — | — |
| Cost-Sensitive SVM | **0.9608** | — | — | — |
| **SMOTE + RF** | — | **0.9029** | **0.9316** | **0.9295** ✓ |

---

## Key Findings

- **No single technique is universally optimal** — dataset-specific combinations of resampling, cost-sensitive learning, ensemble methods, and threshold tuning yield the best results.
- **Threshold optimization is critical** for extreme imbalance: lowering the decision threshold from 0.5 to 0.064 reduced total fraud detection cost from $11,503 to $5,041.
- **Cost-sensitive Gradient Boosting** is most effective for business datasets (Bank Marketing), achieving the lowest cost while maximizing recall.
- **SMOTE + Random Forest** delivers the best balance of precision, recall, F1, and AUC for healthcare classification.
- Traditional accuracy is a misleading metric for imbalanced data — **recall, F1-score, PR-AUC, and total cost** are more appropriate.

---

## Installation

```bash
git clone https://github.com/your-username/cost-sensitive-ml.git
cd cost-sensitive-ml
pip install -r requirements.txt
```

---

## How to Run

```bash
# Dataset 1: Credit Card Fraud Detection
jupyter notebook notebooks/01_credit_card_fraud.ipynb

# Dataset 2: Bank Marketing
jupyter notebook notebooks/02_bank_marketing.ipynb

# Dataset 3: Heart Disease Prediction
jupyter notebook notebooks/03_heart_disease.ipynb
```

---

## Requirements

```
Python >= 3.8
scikit-learn
imbalanced-learn
pandas
numpy
matplotlib
seaborn
xgboost
jupyter
```

Install all dependencies:
```bash
pip install -r requirements.txt
```

---

## References

1. J. Smith and R. Kumar, "A Systematic Study on Imbalanced Learning Techniques," *Expert Systems with Applications*, vol. 240, 2025.
2. A. Sharma et al., "A Survey of Imbalanced Classification Methods," *Artificial Intelligence Review*, vol. 57, no. 4, 2024.
3. M. Ali and S. Khan, "Imbalanced Data Problem in Machine Learning: A Review," *Journal of Data Science*, vol. 18, no. 2, 2024.
4. L. Zhang et al., "Cost-Sensitive Learning Strategies for High-Dimensional and Imbalanced Data," *Knowledge-Based Systems*, vol. 280, 2025.
5. S. Patel and K. Verma, "Cost-Sensitive Learning for Medical Data Classification," *Artificial Intelligence Review*, vol. 56, 2024.
6. R. Mehta and D. Shah, "Cost-Sensitive Intrusion Detection Systems for Imbalanced Data," *Electronics*, vol. 14, no. 1, 2024.
7. Y. Chen et al., "Robust Loss Functions for Cost-Sensitive Learning," *Machine Learning Journal*, vol. 113, no. 3, 2025.
8. F. Garcia et al., "Cost-Sensitive Deep Neural Networks for Medical Prediction," *IEEE Access*, vol. 12, 2024.
9. H. Zhao and Q. Li, "Cost-Sensitive Ensemble Kernel Learning for Streaming Data," *Knowledge-Based Systems*, vol. 266, 2024.
10. X. Wu and Z. Zhou, "Multi-view Cost-Sensitive Learning Using Asymmetric Loss Functions," *Neurocomputing*, vol. 550, 2023.
11. T. Nguyen and L. Pham, "Two-Stage Cost-Sensitive Learning with Bounded Loss," *Knowledge-Based Systems*, vol. 290, 2024.

---

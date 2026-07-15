# Credit Card Fraud Detection

A comparison of classical machine learning and deep learning approaches for detecting fraudulent credit card transactions on a highly imbalanced dataset.

## Overview

Credit card fraud accounts for a tiny fraction of all transactions (roughly 0.17% in this dataset), which makes it a hard classification problem: a model that just predicts "not fraud" every time would already be 99.8% accurate while being completely useless. This project builds and compares four models — Logistic Regression, Random Forest, XGBoost, and a feedforward neural network — with a focus on precision, recall, and ROC-AUC rather than raw accuracy.

## Dataset

[Kaggle Credit Card Fraud Detection dataset](https://www.kaggle.com/mlg-ulb/creditcardfraud) — 284,807 transactions from European cardholders over two days, 492 labeled as fraud. Features V1-V28 are PCA-transformed for confidentiality; `Amount` and `Time` are the only raw features.

## Project structure

```
├── fraud_detection.ipynb     # main notebook: EDA, preprocessing, modeling, evaluation
├── final_model_random_forest.pkl   # trained Random Forest model (selected as best)
├── scaler.pkl                 # StandardScaler fitted on Amount/Time
└── README.md
```

## Approach

1. **EDA** — class distribution, amount/time patterns by class, correlation analysis, and a t-SNE projection to visually check class separability.
2. **Preprocessing** — scaled `Amount` and `Time`, stratified 80/20 train/test split, SMOTE oversampling applied to the training set only.
3. **Modeling** — Logistic Regression, Random Forest, and XGBoost tuned via cross-validated search; a PyTorch feedforward network (two hidden layers, dropout, early stopping) trained separately.
4. **Evaluation** — all models tested on the original, untouched (imbalanced) test set using precision, recall, F1, ROC-AUC, confusion matrices, and ROC/precision-recall curves.

## Results

| Model | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|
| Random Forest | 0.82 | 0.77 | 0.79 | 0.973 |
| Logistic Regression | 0.05 | 0.87 | 0.10 | 0.962 |
| XGBoost | 0.70 | 0.78 | 0.74 | 0.959 |
| Neural Network | 0.72 | 0.80 | 0.76 | 0.947 |

**Random Forest was selected as the final model**, offering the best balance between catching fraud and avoiding false alarms. Logistic Regression catches slightly more fraud but at the cost of an impractical number of false positives (95% of its flags are wrong).

The most predictive feature across both tree-based models is `V14`, consistently, though as a PCA component its real-world meaning isn't known.

## Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
xgboost
imbalanced-learn
torch
kagglehub
```

## Running the notebook

Designed to run in Google Colab or Kaggle. The dataset is pulled automatically via `kagglehub`; no manual download needed. A GPU speeds up the neural network training step but isn't required.

## Limitations

- The dataset spans only two days, so it can't reflect how fraud patterns shift over longer periods.
- Most features are PCA-transformed, which limits interpretability of what's actually driving predictions.
- Results are specific to this dataset's class distribution and may not generalize directly to a live transaction stream without retraining.

## Author

Parsa Saadatmand — Applied Data Science

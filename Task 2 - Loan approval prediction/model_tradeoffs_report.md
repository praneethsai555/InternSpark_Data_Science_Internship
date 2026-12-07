# Loan Approval Prediction — Model Report

## Data
- CSV: `loan_prediction.csv`
- Rows after cleaning: 614
- Target: `Loan_Status`
- Target encoding: 1=approved/positive; 0=rejected/negative
- Predictors: 11
- Identifier columns removed: ['Loan_ID']

## Methodology
- Stratified train/validation/test split: 60% / 20% / 20%.
- Missing numeric values: median imputation.
- Missing categorical values: most-frequent imputation.
- Categorical data: one-hot encoding.
- Numeric data: standard scaling.
- Class imbalance: class weights.
- Models compared: Logistic Regression and Random Forest.
- Threshold selected by validation-set F1; final metrics use the untouched test set.

## Validation comparison
              model  threshold  accuracy  precision   recall       f1  roc_auc
Logistic Regression       0.20  0.796748   0.775701 0.988095 0.869110 0.697192
      Random Forest       0.38  0.788618   0.778846 0.964286 0.861702 0.736264

## Final test metrics
- Selected model: **Logistic Regression**
- Threshold: **0.20**
- Accuracy: 0.854
- Precision: 0.832
- Recall: 0.988
- F1: 0.903
- ROC-AUC: 0.8563467492260063

## Business interpretation
Precision measures how often positive predictions are correct. Recall measures how many actual positive cases are identified. F1 balances precision and recall. ROC-AUC measures ranking ability across thresholds. False approvals and false rejections have different business costs; the threshold should be chosen with risk and compliance stakeholders.

The threshold above maximizes validation F1 among the tested thresholds. It is a starting point, not a production policy.

## Limitations
This is an educational decision-support project. Dataset labels and quality affect results. Do not use this model for real loan decisions without independent validation, fairness review, explainability, governance, and regulatory compliance.

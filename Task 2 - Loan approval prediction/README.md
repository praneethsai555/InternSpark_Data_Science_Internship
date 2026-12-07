# InternSpark Data Science Internship — Loan Approval Prediction

## Task goal
Build a supervised machine-learning model to predict loan approval using borrower/application features. The task covers preprocessing, class imbalance, model comparison, evaluation and business interpretation.

## Dataset
Download the dataset linked in your InternSpark instructions:
[Kaggle — Loan Approval Prediction Case Study](https://www.kaggle.com/datasets/bhanupratapbiswas/loan-approval-prediction-case-study)

1. Sign in to Kaggle if required and download the dataset.
2. Extract the ZIP.
3. Copy the main CSV file into this project's `data` folder.
4. Keep its original filename. The script finds the largest non-empty CSV in `data`.

Please do not upload the CSV to GitHub unless its licence and internship rules permit redistribution. `.gitignore` excludes CSV files in `data`.

## Setup (Windows / VS Code)
Open this folder in VS Code, then **Terminal → New Terminal**.

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
If activation is not blocked, the `Set-ExecutionPolicy` command can be skipped.

## Run
```powershell
python src/train.py
```
Or open `Loan_Approval_Prediction.ipynb` and run its cells from top to bottom.

## Pipeline
- Loads and cleans the dataset, identifies a common loan approval target column.
- Removes duplicate rows, missing target rows and ID columns.
- Median-imputes numeric columns; mode-imputes categorical columns.
- Scales numeric features and one-hot encodes categorical features.
- Handles class imbalance using class weights.
- Compares Logistic Regression and Random Forest.
- Selects threshold using validation F1; reports final metrics on held-out test data.
- Creates accuracy, precision, recall, F1 and ROC-AUC results.

## Generated outputs
`outputs/` contains model comparison CSV, test metrics JSON, test predictions CSV, target distribution chart, confusion matrix, ROC curve and a short business report. `models/loan_approval_model.joblib` stores the trained pipeline and is ignored by Git.

## GitHub
If this is part of your existing `InternSpark_Data_Science_Internship` repository, place this folder inside the correct task folder (for example `Task_2`) and commit from the main repository root. If this is a standalone repository, run:

```powershell
git init
git add .
git commit -m "Add InternSpark loan approval prediction task"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/InternSpark_Data_Science_Internship.git
git push -u origin main
```
Replace `YOUR_USERNAME` with your GitHub username and use the URL copied from your repository. If your repo already has a remote or previous tasks, do not run `git init` or `git remote add origin` again; instead, copy the files into the existing repo and run `git add .`, `git commit`, and `git push`.

## Disclaimer
Educational project only. Do not use the model for actual lending decisions without independent validation, fairness review, explainability, governance and compliance.

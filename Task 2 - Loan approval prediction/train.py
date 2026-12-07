from pathlib import Path
import json, warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay

warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
MODELS = ROOT / "models"
OUT.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True)
SEED = 42

def norm(s):
    return "".join(ch.lower() for ch in str(s).strip() if ch.isalnum())

def load_csv():
    files = [p for p in DATA.glob("*.csv") if p.is_file() and p.stat().st_size > 0]
    if not files:
        raise FileNotFoundError(f"No non-empty CSV in {DATA}. Download the Kaggle dataset, extract it, and copy its CSV into data/.")
    path = max(files, key=lambda p: p.stat().st_size)
    try:
        df = pd.read_csv(path, low_memory=False)
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin1", low_memory=False)
    return path, df

def find_target(columns):
    normalized = {norm(c): c for c in columns}
    candidates = ["loanstatus", "loanapproved", "loanapproval", "approvalstatus", "approved", "target"]
    for key in candidates:
        if key in normalized:
            return normalized[key]
    for key, original in normalized.items():
        if "loan" in key and any(word in key for word in ["status", "approval", "approved"]):
            return original
    raise ValueError("Target column not found. Check the CSV columns; expected e.g. Loan_Status or loan_status.")

def encode_y(series):
    vals = series.astype(str).str.strip().str.lower()
    positive = {"approved", "approve", "yes", "y", "true", "1", "accepted", "eligible"}
    negative = {"rejected", "reject", "no", "n", "false", "0", "denied", "not approved", "ineligible"}
    unique = set(vals.dropna().unique())
    if unique and unique.issubset(positive | negative):
        return vals.map(lambda v: 1 if v in positive else 0).astype(int), "1=approved/positive; 0=rejected/negative"
    numeric = pd.to_numeric(series, errors="coerce")
    unique_num = sorted(numeric.dropna().unique())
    if len(unique_num) == 2:
        mapping = {unique_num[0]: 0, unique_num[1]: 1}
        return numeric.map(mapping).astype(int), str(mapping)
    labels = sorted(series.dropna().astype(str).str.strip().unique())
    if len(labels) != 2:
        raise ValueError(f"Binary target required; found {len(labels)} classes: {labels}")
    mapping = {labels[0]: 0, labels[1]: 1}
    return series.astype(str).str.strip().map(mapping).astype(int), str(mapping)

def build_pipeline(X, model):
    nums = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    cats = [c for c in X.columns if c not in nums]
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(handle_unknown="ignore"))])
    prep = ColumnTransformer([("num", numeric, nums), ("cat", categorical, cats)])
    return Pipeline([("preprocess", prep), ("classifier", model)])

def metrics(y, pred, prob):
    try: auc = float(roc_auc_score(y, prob))
    except ValueError: auc = None
    return {"accuracy": float(accuracy_score(y, pred)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "roc_auc": auc}

def main():
    path, df = load_csv()
    df.columns = [str(c).strip() for c in df.columns]
    df = df.dropna(how="all").drop_duplicates()
    target = find_target(df.columns)
    df = df.dropna(subset=[target]).copy()
    y, mapping = encode_y(df[target])
    X = df.drop(columns=[target])
    id_cols = [c for c in X.columns if norm(c) in {"id", "loanid", "applicationid", "applicantid"}]
    X = X.drop(columns=id_cols, errors="ignore").dropna(axis=1, how="all")
    if X.empty: raise ValueError("No predictor columns left after removing target and IDs.")
    counts = y.value_counts()
    if len(counts) != 2 or counts.min() < 3:
        raise ValueError(f"Need at least 3 rows per class. Class counts: {counts.to_dict()}")

    # Stratified 60/20/20 train/validation/test split.
    X_trainval, X_test, y_trainval, y_test = train_test_split(X, y, test_size=.20, random_state=SEED, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_trainval, y_trainval, test_size=.25, random_state=SEED, stratify=y_trainval)
    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=250, class_weight="balanced_subsample", random_state=SEED, n_jobs=-1)
    }
    threshold_grid = np.arange(.20, .81, .02)
    results, fitted = [], {}
    for name, estimator in candidates.items():
        pipe = build_pipeline(X, estimator)
        pipe.fit(X_train, y_train)
        p = pipe.predict_proba(X_val)[:, 1]
        best_t, best_f1 = .5, -1
        for t in threshold_grid:
            f = f1_score(y_val, (p >= t).astype(int), zero_division=0)
            if f > best_f1: best_t, best_f1 = float(t), float(f)
        pred = (p >= best_t).astype(int)
        results.append({"model": name, "threshold": best_t, **metrics(y_val, pred, p)})
        fitted[name] = pipe
        print(f"{name}: validation F1={best_f1:.3f}, selected threshold={best_t:.2f}")
    comparison = pd.DataFrame(results).sort_values("f1", ascending=False)
    comparison.to_csv(OUT / "validation_model_comparison.csv", index=False)
    winner = comparison.iloc[0]["model"]
    threshold = float(comparison.iloc[0]["threshold"])
    model = fitted[winner]

    prob = model.predict_proba(X_test)[:, 1]
    pred = (prob >= threshold).astype(int)
    final = metrics(y_test, pred, prob)
    final.update({"selected_model": winner, "threshold": threshold, "target_column": target,
                  "target_mapping": mapping, "dataset_file": path.name, "rows_after_cleaning": int(len(df)),
                  "predictor_count": int(X.shape[1]), "removed_id_columns": id_cols,
                  "train_rows": int(len(X_train)), "validation_rows": int(len(X_val)), "test_rows": int(len(X_test))})
    (OUT / "test_metrics.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    pd.DataFrame({"actual": y_test.to_numpy(), "predicted": pred, "positive_probability": prob}).to_csv(OUT / "test_predictions.csv", index=False)
    joblib.dump({"pipeline": model, "threshold": threshold, "target_column": target, "target_mapping": mapping, "feature_columns": X.columns.tolist()}, MODELS / "loan_approval_model.joblib")

    plt.figure(figsize=(7,5)); y.value_counts().sort_index().plot(kind="bar")
    plt.title("Loan Approval Target Distribution"); plt.xlabel("Target (0=negative, 1=positive)"); plt.ylabel("Applications"); plt.tight_layout()
    plt.savefig(OUT / "target_distribution.png", dpi=150); plt.close()
    cm = confusion_matrix(y_test, pred, labels=[0,1])
    ConfusionMatrixDisplay(cm, display_labels=["Class 0", "Class 1"]).plot(values_format="d")
    plt.title(f"Test Confusion Matrix - {winner}"); plt.tight_layout(); plt.savefig(OUT / "confusion_matrix.png", dpi=150); plt.close()
    if final["roc_auc"] is not None:
        RocCurveDisplay.from_predictions(y_test, prob); plt.title(f"Test ROC Curve - {winner}")
        plt.tight_layout(); plt.savefig(OUT / "roc_curve.png", dpi=150); plt.close()

    report = f"""# Loan Approval Prediction — Model Report

## Data
- CSV: `{path.name}`
- Rows after cleaning: {len(df)}
- Target: `{target}`
- Target encoding: {mapping}
- Predictors: {X.shape[1]}
- Identifier columns removed: {id_cols if id_cols else "None found"}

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
{comparison.to_string(index=False)}

## Final test metrics
- Selected model: **{winner}**
- Threshold: **{threshold:.2f}**
- Accuracy: {final['accuracy']:.3f}
- Precision: {final['precision']:.3f}
- Recall: {final['recall']:.3f}
- F1: {final['f1']:.3f}
- ROC-AUC: {final['roc_auc'] if final['roc_auc'] is not None else 'Unavailable'}

## Business interpretation
Precision measures how often positive predictions are correct. Recall measures how many actual positive cases are identified. F1 balances precision and recall. ROC-AUC measures ranking ability across thresholds. False approvals and false rejections have different business costs; the threshold should be chosen with risk and compliance stakeholders.

The threshold above maximizes validation F1 among the tested thresholds. It is a starting point, not a production policy.

## Limitations
This is an educational decision-support project. Dataset labels and quality affect results. Do not use this model for real loan decisions without independent validation, fairness review, explainability, governance, and regulatory compliance.
"""
    (OUT / "model_tradeoffs_report.md").write_text(report, encoding="utf-8")
    print("\n=== FINAL HELD-OUT TEST RESULTS ===")
    print("Selected model:", winner, "| Threshold:", threshold)
    for k in ["accuracy","precision","recall","f1","roc_auc"]: print(f"{k}: {final[k]}")
    print("Charts, metrics and report saved in outputs/")

if __name__ == "__main__":
    main()

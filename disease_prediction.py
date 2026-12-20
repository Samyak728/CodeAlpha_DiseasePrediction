"""
CodeAlpha ML Internship - Task 4: Disease Prediction from Medical Data

Predicts the possibility of disease from structured patient data.
Models: SVM, Logistic Regression, Random Forest, XGBoost (falls back to
scikit-learn GradientBoosting if xgboost is not installed).

Usage
-----
  # Breast Cancer Wisconsin (Diagnostic) - UCI dataset bundled with scikit-learn
  python disease_prediction.py

  # Any other tabular medical dataset (e.g. UCI Heart Disease, Pima Diabetes)
  python disease_prediction.py --csv heart.csv --target target
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

try:
    from xgboost import XGBClassifier
    HAVE_XGB = True
except ImportError:
    HAVE_XGB = False

RS = 42
OUT = "outputs"


def load_data(args):
    if args.csv:
        df = pd.read_csv(args.csv)
        y = df[args.target].astype(int)
        y = (y > 0).astype(int)  # multi-level severity (e.g. Heart Disease 0-4) -> disease yes/no
        X = df.drop(columns=[args.target]).select_dtypes(include=[np.number])
        return X, y, args.csv, ["no disease", "disease"]
    d = load_breast_cancer(as_frame=True)
    # sklearn encodes malignant=0, benign=1; flip so 1 = malignant (the "disease")
    y = (d.target == 0).astype(int)
    return d.data, y, "Breast Cancer Wisconsin (Diagnostic), UCI", ["benign", "malignant"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--target", default="target")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    X, y, source, labels = load_data(args)
    print(f"Dataset: {source}  samples={len(X)} features={X.shape[1]} positive_rate={y.mean():.3f}")

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RS)

    boosted = (XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                             eval_metric="logloss", random_state=RS)
               if HAVE_XGB else GradientBoostingClassifier(random_state=RS))
    boosted_name = "XGBoost" if HAVE_XGB else "Gradient Boosting (XGBoost substitute)"

    def pipe(clf):
        return Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("sc", StandardScaler()), ("clf", clf)])

    # SVM and Logistic Regression get a small hyper-parameter search
    svm = GridSearchCV(pipe(SVC(probability=True, random_state=RS)),
                       {"clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 0.01, 0.1]},
                       cv=5, scoring="roc_auc")
    logreg = GridSearchCV(pipe(LogisticRegression(max_iter=2000)),
                          {"clf__C": [0.01, 0.1, 1, 10]}, cv=5, scoring="roc_auc")
    models = {
        "SVM": svm,
        "Logistic Regression": logreg,
        "Random Forest": pipe(RandomForestClassifier(n_estimators=300, random_state=RS)),
        boosted_name: pipe(boosted),
    }

    cv = StratifiedKFold(5, shuffle=True, random_state=RS)
    rows, fitted, probas = [], {}, {}
    for name, m in models.items():
        m.fit(X_tr, y_tr)
        if isinstance(m, GridSearchCV):
            print(f"{name} best params: {m.best_params_}")
        pred, proba = m.predict(X_te), m.predict_proba(X_te)[:, 1]
        fitted[name], probas[name] = m, proba
        cv_auc = cross_val_score(m.best_estimator_ if isinstance(m, GridSearchCV) else m,
                                 X_tr, y_tr, cv=cv, scoring="roc_auc").mean()
        rows.append(dict(Model=name, Accuracy=accuracy_score(y_te, pred),
                         Precision=precision_score(y_te, pred), Recall=recall_score(y_te, pred),
                         F1=f1_score(y_te, pred), ROC_AUC=roc_auc_score(y_te, proba),
                         CV_ROC_AUC=cv_auc))
        print(f"\n=== {name} ===")
        print(classification_report(y_te, pred, target_names=labels))

    res = pd.DataFrame(rows).set_index("Model").round(4)
    print("\nSummary (hold-out test set):\n", res)
    res.to_csv(f"{OUT}/model_comparison.csv")

    plt.figure(figsize=(6, 5))
    for n, p in probas.items():
        fpr, tpr, _ = roc_curve(y_te, p)
        plt.plot(fpr, tpr, label=f"{n} (AUC={roc_auc_score(y_te, p):.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=.4)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC curves - disease prediction"); plt.legend(fontsize=8); plt.tight_layout()
    plt.savefig(f"{OUT}/roc_curves.png", dpi=150); plt.close()

    # For a medical screen, missing a sick patient (false negative) is the costly error,
    # so the best model is picked by Recall first, then ROC-AUC.
    best = res.sort_values(["Recall", "ROC_AUC"], ascending=False).index[0]
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_estimator(fitted[best], X_te, y_te, display_labels=labels,
                                          ax=ax, colorbar=False)
    ax.set_title(f"Confusion matrix - {best}", fontsize=9)
    plt.tight_layout(); plt.savefig(f"{OUT}/confusion_matrix_best.png", dpi=150); plt.close()

    rf = fitted["Random Forest"]
    imp = pd.Series(rf.named_steps["clf"].feature_importances_, index=X.columns).sort_values()
    imp.tail(10).plot.barh(figsize=(7, 5), title="Random Forest - top 10 features")
    plt.tight_layout(); plt.savefig(f"{OUT}/feature_importance.png", dpi=150); plt.close()

    print(f"\nBest model (Recall, then ROC-AUC): {best}. Outputs saved in ./{OUT}/")


if __name__ == "__main__":
    main()

# CodeAlpha Task 4: Disease Prediction from Medical Data

Predicts whether a tumour is malignant from patient measurements, using the
**Breast Cancer Wisconsin (Diagnostic)** dataset from the UCI ML Repository
(569 samples, 30 numeric features).

## Approach
- Pipeline: median imputation, standard scaling, classifier (no leakage).
- Models: **SVM**, **Logistic Regression** (both tuned with 5-fold GridSearchCV), **Random Forest**, and **XGBoost** (the script uses `xgboost` if installed, otherwise scikit-learn's Gradient Boosting).
- Stratified 80/20 split, plus 5-fold cross-validated ROC-AUC.
- Best model is chosen by **Recall first**, since missing a malignant case is the costly error.

## Run
```bash
pip install -r requirements.txt
python disease_prediction.py                                   # breast cancer (bundled)
python disease_prediction.py --csv heart.csv --target target   # e.g. UCI Heart Disease / Diabetes
```
Outputs go to `outputs/`.

## Results (hold-out test set, 114 patients)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| SVM | 0.983 | 1.000 | 0.952 | 0.976 | 0.996 |
| Logistic Regression | 0.974 | 0.976 | 0.952 | 0.964 | 0.986 |
| Random Forest | 0.974 | 1.000 | 0.929 | 0.963 | 0.994 |
| Gradient Boosting* | 0.965 | 1.000 | 0.905 | 0.950 | 0.995 |

*Run here without `xgboost` installed, so scikit-learn Gradient Boosting was used. With `pip install xgboost` the script uses real XGBoost automatically; update this row after you re-run.

This is an educational project, not a clinical tool.

## Files
`disease_prediction.py`, `requirements.txt`, `outputs/` (comparison table, ROC curves, confusion matrix, feature importance).

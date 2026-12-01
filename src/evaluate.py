import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

df = pd.read_csv("results/tables/pred_logreg_time_seed42.csv")

y_true = df["y_true"]
p = df["p_anomaly"]


threshold = 0.5
y_pred = (p >= threshold).astype(int)


print(f"=== Evaluate (Threshold = {threshold}) ===")
print(f"ROC-AUC:     {roc_auc_score(y_true, p):.4f}")
print(f"PR-AUC:      {average_precision_score(y_true, p):.4f}")
print(f"Brier Score: {brier_score_loss(y_true, p):.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))

print(classification_report(y_true, y_pred, digits=4))

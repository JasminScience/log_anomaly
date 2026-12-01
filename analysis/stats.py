import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, average_precision_score
from src.config import N_BOOTSTRAP

THRESHOLD = 0.5


def metrics(y, p):
    pred = (p >= THRESHOLD).astype(int)
    return {
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "pr_auc": average_precision_score(y, p),
    }


def bootstrap_ci(y, p, n=N_BOOTSTRAP, seed=42):
    rng = np.random.default_rng(seed)
    samples = {"precision": [], "recall": [], "pr_auc": []}
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))   
        if y[idx].sum() == 0:                   
            continue
        for name, value in metrics(y[idx], p[idx]).items():
            samples[name].append(value)
    return {name: (np.percentile(v, 2.5), np.percentile(v, 97.5))
            for name, v in samples.items()}


if __name__ == "__main__":
    df = pd.read_csv("results/tables/pred_logreg_time_seed42.csv")
    y, p = df["y_true"].values, df["p_anomaly"].values

    point = metrics(y, p)
    ci = bootstrap_ci(y, p)
    for name in point:
        print("%-9s %.4f  [95%% CI: %.4f, %.4f]" % (name, point[name], *ci[name]))
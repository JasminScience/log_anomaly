import pandas as pd
from analysis.stats import metrics, bootstrap_ci
from analysis.calibration import calibrate_file
from src.config import SEEDS

TABLES_DIR = "results/tables"


def summarize():
    rows = []
    for model in ["logreg", "rf"]:
        for split in ["time", "random"]:
            per_seed = []
            for seed in SEEDS:
                df = pd.read_csv(f"{TABLES_DIR}/pred_{model}_{split}_seed{seed}.csv")
                y, p = df["y_true"].values, df["p_anomaly"].values
                m = metrics(y, p)
                m["ece"] = calibrate_file(model, split, seed)[1]
                per_seed.append(m)
            res = pd.DataFrame(per_seed)

        
            df0 = pd.read_csv(f"{TABLES_DIR}/pred_{model}_{split}_seed{SEEDS[0]}.csv")
            ci = bootstrap_ci(df0["y_true"].values, df0["p_anomaly"].values)

            row = {"model": model, "split": split}
            for col in ["precision", "recall", "pr_auc", "ece"]:
                row[col + "_mean"] = res[col].mean()
                row[col + "_std"] = res[col].std()
            for col in ["precision", "recall", "pr_auc"]:
                row[col + "_ci"] = "[%.3f, %.3f]" % ci[col]
            rows.append(row)

    table = pd.DataFrame(rows)
    table.to_csv(f"{TABLES_DIR}/summary.csv", index=False)
    return table


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)
    print(summarize().round(4))
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TABLES_DIR = "results/tables"
FIGURES_DIR = "results/figures"


def get_calibration_bins(y, p, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (p >= bins[i]) & (p <= bins[i + 1]) 
        else:
            mask = (p >= bins[i]) & (p < bins[i + 1])

        if mask.sum() > 0:
            rows.append((
                float(p[mask].mean()),   
                float(y[mask].mean()),   
                float(mask.mean()),      
                int(mask.sum()),       
            ))
    return rows


def compute_ece(rows):
    return sum(w * abs(acc - conf) for conf, acc, w, n in rows)


def plot_reliability_diagram(rows, ece_val, save_path, title="Reliability Diagram"):
    confs = [r[0] for r in rows]
    accs = [r[1] for r in rows]

    plt.figure(figsize=(6, 6))
    plt.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    plt.plot(confs, accs, marker="o", label=f"Model (ECE = {ece_val:.4f})")

    for c, a, w, n in rows:
        plt.annotate(str(n), (c, a), textcoords="offset points",
                     xytext=(0, 14) if n > 1000 else (0, 6))

    plt.xlabel("Prediction Probability")
    plt.ylabel("Real frequency of anomalies")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def calibrate_file(model_type, split_name, seed):
    
    path = f"{TABLES_DIR}/pred_{model_type}_{split_name}_seed{seed}.csv"
    df = pd.read_csv(path)
    y = df["y_true"].values
    p = df["p_anomaly"].values
    rows = get_calibration_bins(y, p)
    return rows, compute_ece(rows)


if __name__ == "__main__":
    Path(FIGURES_DIR).mkdir(parents=True, exist_ok=True)
    seed = 42
    for model_type in ["logreg", "rf"]:
        for split_name in ["time", "random"]:
            rows, ece = calibrate_file(model_type, split_name, seed)
            print(f"ECE ({model_type}, {split_name}, seed {seed}): {ece:.4f}")
            for i, (conf, acc, w, n) in enumerate(rows):
                print(f"  Bin {i+1:2d}: conf={conf:.4f} | acc={acc:.4f} | n={n}")
            out_fig = f"{FIGURES_DIR}/reliability_{model_type}_{split_name}_seed{seed}.png"
            plot_reliability_diagram(
                rows, ece, out_fig,
                title=f"Reliability: {model_type}, {split_name} split",
            )
            print(f"  Saved: {out_fig}")
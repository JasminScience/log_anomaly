import re
import pandas as pd
from src.config import PROCESSED_PATH, FEATURES_PATH


def clean_log_text(text: str) -> str:
    text = re.sub(r"0x[0-9a-fA-F]+", "HEX", text)
    text = re.sub(r"\b\d+\b", "NUM", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def windows_dt(freq="1min"):
    df = pd.read_parquet(PROCESSED_PATH)
    df["clean_text"] = df["text"].apply(clean_log_text)

    df["dt"] = pd.to_datetime(df["timestamp"], unit="s")
    group = df.resample(freq, on="dt")

    windows = pd.DataFrame({
        "log_count": group["text"].count(),
        "unique_msgs": group["clean_text"].nunique(),
        "is_anomaly": group["is_anomaly"].max(),
        "window_text": group["clean_text"].apply(lambda s: " ".join(s)),
    })

    windows = windows[windows["log_count"] > 0].copy()
    windows["is_anomaly"] = windows["is_anomaly"].astype(int)

    return windows


if __name__ == "__main__":
    w = windows_dt()
    w.to_parquet(FEATURES_PATH)
    print("Windows:", len(w))
    print("Anomaly: %.2f%%" % (100 * w["is_anomaly"].mean()))
    print("From:", w.index.min(), "To:", w.index.max())
    print(w[["log_count", "unique_msgs", "is_anomaly"]].head())
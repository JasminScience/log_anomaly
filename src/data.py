import pandas as pd 
from src.config import RAW_PATH, PROCESSED_PATH

def parse_bgl(path= RAW_PATH):
    rows = []
    with open(path, "r", encoding="utf-8", errors = "ignore") as f:
        for line in f:
            parts = line.rstrip("\n").split(" ", 8)
            if len(parts) < 9:
                continue
            label, ts = parts[0], parts[1]
            if not ts.isdigit():
                continue
            rows.append((int(ts), label != "-", parts[8]))

    df = pd.DataFrame(rows, columns = ["timestamp", "is_anomaly", "text"])
    return df.sort_values("timestamp", kind="stable").reset_index(drop=True)

if __name__ == "__main__":
    df = parse_bgl()
    df.to_parquet(PROCESSED_PATH, index = False)
    print("Rows", len(df))
    print("Anomaly: %.2f%%" % (100 * df["is_anomaly"].mean()))
    print("From:", pd.to_datetime(df["timestamp"].min(), unit="s"),
          "To:", pd.to_datetime(df["timestamp"].max(), unit="s"))
    print(df.head())
        


  




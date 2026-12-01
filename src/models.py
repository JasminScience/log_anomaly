import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from src.config import FEATURES_PATH, SEEDS, TRAIN_FRAC

TABLES_DIR = "results/tables"
MODEL_TYPES = ["logreg", "rf"]


def split_by_time(train_frac=TRAIN_FRAC):
    w = pd.read_parquet(FEATURES_PATH)
    n_train = int(len(w) * train_frac)
    return w.iloc[:n_train], w.iloc[n_train:]


def split_random(seed, train_frac=TRAIN_FRAC):
    w = pd.read_parquet(FEATURES_PATH)
    return train_test_split(
        w, test_size=1 - train_frac, random_state=seed, shuffle=True
    )


def fit_predict(train, test, model_type="logreg", seed=42):
    tfidf = TfidfVectorizer(max_features=2000)
    X_train = tfidf.fit_transform(train["window_text"])
    X_test = tfidf.transform(test["window_text"])

    if model_type == "logreg":
        model = LogisticRegression(max_iter=1000, random_state=seed)
    elif model_type == "rf":
        model = RandomForestClassifier(
            n_estimators=100, random_state=seed, n_jobs=-1
        )
    else:
        raise ValueError(f"Model i panjohur: {model_type}")

    model.fit(X_train, train["is_anomaly"])
    return model.predict_proba(X_test)[:, 1]


def save_predictions(test, p, model_type, split_name, seed):
    out = pd.DataFrame(
        {"y_true": test["is_anomaly"].values, "p_anomaly": p},
        index=test.index,
    )
    
    out.to_csv(f"{TABLES_DIR}/pred_{model_type}_{split_name}_seed{seed}.csv")


if __name__ == "__main__":

    train_t, test_t = split_by_time()
    for seed in SEEDS:
        for model_type in MODEL_TYPES:
            p = fit_predict(train_t, test_t, model_type, seed)
            save_predictions(test_t, p, model_type, "time", seed)
        print(f"[Time split | seed {seed}] u ruajt.")


    for seed in SEEDS:
        train_r, test_r = split_random(seed)
        for model_type in MODEL_TYPES:
            p = fit_predict(train_r, test_r, model_type, seed)
            save_predictions(test_r, p, model_type, "random", seed)
        print(f"[Random split | seed {seed}] saved.")
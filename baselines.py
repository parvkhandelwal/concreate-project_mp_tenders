"""Chronological real-data baselines for the 2024/2025 MP Tender pilot."""
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (
    FEATURES_CSV,
    HISTORY_WINDOW_DAYS,
    MIN_COMPARABLES,
    RESULTS_DIR,
    TEST_YEAR,
    TRAIN_YEAR,
)


QUANTILES = [0.1, 0.5, 0.9]
QUANTILE_NAMES = ["q10", "q50", "q90"]
CATEGORICAL = ["category", "organization_chain"]
NUMERIC = [
    "log_estimated_value",
    "fin_year",
    "month",
    "published_date_missing",
    "history_category_ratio_median",
]


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    data = pd.read_csv(FEATURES_CSV, parse_dates=["published_date", "award_date"])
    data = data[data["usable"] & data["bid_ratio"].notna()].copy()
    train = data[data["year"] == TRAIN_YEAR].reset_index(drop=True)
    test = data[data["year"] == TEST_YEAR].reset_index(drop=True)
    return train, test


def comparables(
    pool: pd.DataFrame,
    category: str,
    estimate: float,
    tender_date: pd.Timestamp,
) -> pd.DataFrame:
    candidates = pool[
        (pool["category"] == category)
        & (pool["award_date"] < tender_date)
        & ~pool["flag_extreme_ratio"]
    ]
    levels = [
        (0.25, 365),
        (0.50, 365),
        (0.50, 730),
    ]
    for band, days in levels:
        selected = candidates[
            candidates["estimated_value"].between(
                estimate * (1 - band),
                estimate * (1 + band),
            )
            & (
                candidates["published_date"].notna()
                & (
                    candidates["published_date"]
                    >= tender_date - pd.Timedelta(days=days)
                )
            )
        ]
        if len(selected) >= MIN_COMPARABLES:
            return selected
    if len(candidates) >= MIN_COMPARABLES:
        return candidates
    return candidates.iloc[0:0]


def quantiles(values: np.ndarray) -> np.ndarray:
    return np.quantile(values, QUANTILES)


def predict_all(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    predictions = pd.DataFrame(index=test.index)
    overall = quantiles(train["bid_ratio"].to_numpy())
    category_stats = {
        key: quantiles(group["bid_ratio"].to_numpy())
        for key, group in train.groupby("category")
        if len(group) >= MIN_COMPARABLES
    }

    category_predictions = np.zeros((len(test), 3))
    comparable_predictions = np.zeros((len(test), 3))
    for index, row in test.iterrows():
        category_predictions[index] = category_stats.get(row["category"], overall)
        tender_date = (
            row["published_date"]
            if pd.notna(row["published_date"])
            else row["award_date"]
        )
        selected = comparables(
            train,
            row["category"],
            row["estimated_value"],
            tender_date,
        )
        comparable_predictions[index] = (
            quantiles(selected["bid_ratio"].to_numpy())
            if len(selected)
            else overall
        )

    for column, values in [
        ("overall", np.tile(overall, (len(test), 1))),
        ("category", category_predictions),
        ("comparable", comparable_predictions),
    ]:
        for number, name in enumerate(QUANTILE_NAMES):
            predictions[f"ratio_{column}_{name}"] = values[:, number]

    preprocessor = ColumnTransformer(
        [
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL,
            ),
            (
                "numeric",
                make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                NUMERIC,
            ),
        ]
    )
    ridge = make_pipeline(preprocessor, Ridge(alpha=10.0))
    ridge.fit(train[CATEGORICAL + NUMERIC], train["bid_ratio"])
    predictions["ratio_ridge_q50"] = ridge.predict(test[CATEGORICAL + NUMERIC])
    return predictions


def metrics(test: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    actual = test["bid_ratio"]
    for model in ["overall", "category", "comparable", "ridge"]:
        row = {
            "model": model,
            "n": len(test),
            "MAE_median": float(
                np.mean(
                    np.abs(
                        actual
                        - predictions[f"ratio_{model}_q50"]
                    )
                )
            ),
        }
        if model != "ridge":
            lower = predictions[f"ratio_{model}_q10"]
            upper = predictions[f"ratio_{model}_q90"]
            row["coverage_80"] = float(
                ((actual >= lower) & (actual <= upper)).mean()
            )
            row["mean_width"] = float((upper - lower).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    train, test = load()
    predictions = predict_all(train, test)
    result = metrics(test, predictions)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(RESULTS_DIR / "baseline_predictions.csv", index=False)
    result.to_csv(RESULTS_DIR / "baseline_metrics.csv", index=False)
    (RESULTS_DIR / "baseline_run_info.json").write_text(
        json.dumps(
            {
                "train_year": TRAIN_YEAR,
                "test_year": TEST_YEAR,
                "train_rows": len(train),
                "test_rows": len(test),
                "history_window_days": HISTORY_WINDOW_DAYS,
            },
            indent=2,
        )
    )
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()

"""Evaluate real MP Tender baselines and LightGBM on the 2025 holdout."""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import baselines as B
import config as C
import models as M


def metrics(test: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    actual = test["bid_ratio"]
    rows = []
    model_names = [
        "overall",
        "category",
        "comparable",
        "ridge",
        "lgbm",
        "lgbmcal",
    ]
    for model in model_names:
        row = {
            "model": model,
            "n": len(test),
            "MAE_median": float(
                np.mean(np.abs(actual - predictions[f"ratio_{model}_q50"]))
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


def category_metrics(
    test: pd.DataFrame,
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    joined = test.join(predictions)
    for category, group in joined.groupby("category"):
        if len(group) < C.MIN_GROUP:
            continue
        actual = group["bid_ratio"]
        rows.append(
            {
                "category": category,
                "n": len(group),
                "MAE_lgbm": float(
                    np.mean(np.abs(actual - group["ratio_lgbm_q50"]))
                ),
                "MAE_category_baseline": float(
                    np.mean(np.abs(actual - group["ratio_category_q50"]))
                ),
                "coverage_lgbmcal": float(
                    (
                        (actual >= group["ratio_lgbmcal_q10"])
                        & (actual <= group["ratio_lgbmcal_q90"])
                    ).mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def main(force: bool) -> None:
    marker = C.RESULTS_DIR / ".final_done"
    if marker.exists() and not force:
        raise SystemExit(
            "The 2025 holdout was already evaluated. Use --force to override."
        )

    train, test = B.load()
    baseline_predictions = B.predict_all(train, test)
    model_predictions, artifacts = M.fit_predict(train, test)
    predictions = baseline_predictions.join(model_predictions)

    result = metrics(test, predictions)
    subgroup = category_metrics(test, predictions)

    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(C.RESULTS_DIR / "evaluation_predictions.csv", index=False)
    result.to_csv(C.RESULTS_DIR / "evaluation_metrics.csv", index=False)
    subgroup.to_csv(C.RESULTS_DIR / "category_metrics.csv", index=False)

    feature_importance = pd.Series(
        artifacts["models"][0.5].feature_importances_,
        index=artifacts["x_train"].columns,
        name="gain_importance",
    ).sort_values(ascending=False)
    feature_importance.to_csv(C.RESULTS_DIR / "feature_importance.csv")

    coverage = result.dropna(subset=["coverage_80"])
    figure, axis = plt.subplots(figsize=(6, 3.5))
    axis.bar(coverage["model"], coverage["coverage_80"])
    axis.axhline(0.8, color="red", linestyle="--", label="nominal 80%")
    axis.set_ylabel("Empirical coverage")
    axis.set_title("2025 holdout range coverage")
    axis.legend()
    figure.tight_layout()
    figure.savefig(C.RESULTS_DIR / "coverage.png", dpi=130)
    plt.close(figure)

    (C.RESULTS_DIR / "evaluation_run_info.json").write_text(
        json.dumps(
            {
                "train_year": C.TRAIN_YEAR,
                "test_year": C.TEST_YEAR,
                "train_rows": len(train),
                "test_rows": len(test),
                "calibration": artifacts["calibration"],
                "model_params": artifacts["params"],
            },
            indent=2,
        )
    )
    marker.write_text("2025 holdout evaluated")
    print(result.to_string(index=False))
    print("\nCategory metrics:\n", subgroup.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    main(args.force)

"""Build leakage-safe features from the real MP Tender dataset."""
import numpy as np
import pandas as pd

from config import CLEAN_CSV, FEATURES_CSV, HISTORY_WINDOW_DAYS


def history_features(
    data: pd.DataFrame,
    keys: list[str],
    prefix: str,
) -> pd.DataFrame:
    columns = [
        f"{prefix}_n",
        f"{prefix}_ratio_median",
        f"{prefix}_value_median",
    ]
    output = pd.DataFrame(index=data.index, columns=columns, dtype=float)
    pool = data[
        data["usable"]
        & ~data["flag_extreme_ratio"]
        & data["award_date"].notna()
    ]
    pool_groups = {
        key: group.sort_values("award_date")
        for key, group in pool.groupby(keys)
    }
    window = pd.Timedelta(days=HISTORY_WINDOW_DAYS)

    for key, group in data.groupby(keys):
        history = pool_groups.get(key)
        if history is None:
            output.loc[group.index, f"{prefix}_n"] = 0
            continue
        awards = history["award_date"].values
        ratios = history["bid_ratio"].values
        values = history["estimated_value"].values
        for index, published in group["published_date"].items():
            if pd.isna(published):
                output.at[index, f"{prefix}_n"] = 0
                continue
            lower = np.searchsorted(
                awards,
                (published - window).to_datetime64(),
                side="left",
            )
            upper = np.searchsorted(
                awards,
                published.to_datetime64(),
                side="left",
            )
            output.at[index, f"{prefix}_n"] = upper - lower
            if upper > lower:
                output.at[index, f"{prefix}_ratio_median"] = np.nanmedian(
                    ratios[lower:upper]
                )
                output.at[index, f"{prefix}_value_median"] = np.nanmedian(
                    values[lower:upper]
                )
    return output


def build(data: pd.DataFrame) -> pd.DataFrame:
    features = pd.DataFrame(index=data.index)
    features["tender_id"] = data["tender_id"]
    features["year"] = data["year"]
    features["category"] = data["category"]
    features["organization_chain"] = data["organization_chain"]
    features["published_date"] = data["published_date"]
    features["award_date"] = data["award_date"]
    features["estimated_value"] = data["estimated_value"]
    features["log_estimated_value"] = np.log(
        data["estimated_value"].where(data["estimated_value"] > 0)
    )
    features["month"] = data["published_date"].dt.month
    features["month"] = features["month"].fillna(data["award_date"].dt.month)
    features["fin_year"] = np.where(
        features["month"] >= 4,
        data["year"],
        data["year"] - 1,
    )
    features["published_date_missing"] = data["published_date"].isna().astype(int)
    features["tender_title_length"] = data["tender_title"].astype("string").str.len()
    features = features.join(
        history_features(data, ["category"], "history_category")
    )
    features = features.join(
        history_features(data, ["organization_chain"], "history_organization")
    )
    features["bid_ratio"] = data["bid_ratio"]
    features["usable"] = data["usable"]
    features["flag_extreme_ratio"] = data["flag_extreme_ratio"]
    return features


def main() -> None:
    data = pd.read_csv(CLEAN_CSV, parse_dates=["published_date", "award_date"])
    features = build(data)
    features.to_csv(FEATURES_CSV, index=False)
    print(f"Saved {len(features)} rows, {features.shape[1]} columns -> {FEATURES_CSV}")


if __name__ == "__main__":
    main()

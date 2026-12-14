"""Clean and standardize the real MP Tender dataset."""
import json

import pandas as pd

from config import CLEAN_CSV, DATA_DIR, REAL_CSV, RATIO_HIGH, RATIO_LOW


def main() -> None:
    data = pd.read_csv(REAL_CSV)
    log = [{"rule": "input_rows", "rows_affected": len(data)}]

    before = len(data)
    data = data.drop_duplicates(subset="tender_id", keep="first")
    log.append(
        {
            "rule": "drop_duplicate_tender_id",
            "rows_affected": before - len(data),
        }
    )

    for column in ["category", "organization_chain", "tender_title"]:
        data[column] = (
            data[column]
            .astype("string")
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )
    data["organization_chain"] = data["organization_chain"].fillna("Unknown")
    data["category"] = data["category"].str.title()
    data["published_date"] = pd.to_datetime(
        data["published_date"], errors="coerce", format="mixed"
    )
    data["award_date"] = pd.to_datetime(
        data["award_date"], errors="coerce", format="mixed"
    )
    data["estimated_value"] = pd.to_numeric(
        data["estimated_value"], errors="coerce"
    )
    data["awarded_value"] = pd.to_numeric(
        data["awarded_value"], errors="coerce"
    )

    data["bid_ratio"] = data["awarded_value"] / data["estimated_value"]
    data["flag_extreme_ratio"] = (data["bid_ratio"] < RATIO_LOW) | (
        data["bid_ratio"] > RATIO_HIGH
    )
    data["usable"] = (
        data["tender_id"].notna()
        & data["award_date"].notna()
        & (data["estimated_value"] > 0)
        & (data["awarded_value"] > 0)
    )

    log.append(
        {
            "rule": "usable_rows",
            "rows_affected": int(data["usable"].sum()),
        }
    )
    log.append(
        {
            "rule": "flag_extreme_ratio",
            "rows_affected": int(data["flag_extreme_ratio"].sum()),
        }
    )

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    data.sort_values(["year", "award_date", "tender_id"]).to_csv(
        CLEAN_CSV, index=False
    )
    (DATA_DIR / "clean_log.json").write_text(
        json.dumps(log, indent=2), encoding="utf-8"
    )
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()

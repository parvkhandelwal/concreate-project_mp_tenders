"""Normalize the screenshot extraction into a clean real-data table."""
import re

import pandas as pd

from config import RAW_CSV, REAL_CSV


def numeric(value: object) -> float:
    if pd.isna(value):
        return float("nan")
    match = re.search(r"[0-9][0-9,.]*", str(value).replace(",", ""))
    return float(match.group(0).replace(",", "")) if match else float("nan")


def parse_date(value: object) -> pd.Timestamp:
    if pd.isna(value) or not str(value).strip():
        return pd.NaT
    return pd.to_datetime(value, errors="coerce", format="mixed", dayfirst=True)


def main() -> None:
    raw = pd.read_csv(RAW_CSV)
    data = raw.copy()

    data["tender_id"] = data["tender_id"].astype("string").str.strip()
    data["tender_reference_number"] = data["tender_reference_number"].astype("string")
    data["tender_title"] = data["tender_title"].astype("string")
    data["organization_chain"] = data["organization_chain"].astype("string")
    data["category"] = data["category"].replace(
        {
            "Bridge Work": "Bridge Works",
            "Building Work": "Building Works",
            "Irrigation": "Irrigation",
            "Roads": "Road Works",
            "Water Supply": "Water Supply",
        }
    )
    data["published_date"] = data["published_date"].map(parse_date)
    data["award_date"] = data["contract_date"].map(parse_date)
    data["estimated_value"] = data["total_contract_value"].map(numeric)
    data["awarded_value"] = data["awarded_value"].map(numeric)

    data = data.drop_duplicates(subset="tender_id", keep="first")
    data["bid_ratio"] = data["awarded_value"] / data["estimated_value"]
    data["flag_extreme_ratio"] = (data["bid_ratio"] < 0.5) | (
        data["bid_ratio"] > 2.0
    )
    data["usable"] = (
        data["tender_id"].notna()
        & data["award_date"].notna()
        & (data["estimated_value"] > 0)
        & (data["awarded_value"] > 0)
    )

    columns = [
        "source_file",
        "list_source_file",
        "year",
        "category",
        "tender_id",
        "tender_reference_number",
        "tender_title",
        "organization_chain",
        "published_date",
        "award_date",
        "estimated_value",
        "awarded_value",
        "bid_ratio",
        "flag_extreme_ratio",
        "usable",
    ]
    data[columns].to_csv(REAL_CSV, index=False)
    print(f"Prepared {len(data)} unique real records -> {REAL_CSV}")


if __name__ == "__main__":
    main()

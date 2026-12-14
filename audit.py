"""Audit the normalized real MP Tender dataset."""
import json

import pandas as pd

from config import AUDIT_CSV, AUDIT_JSON, REAL_CSV, RESULTS_DIR


def main() -> None:
    data = pd.read_csv(REAL_CSV)
    fields = [
        "tender_id",
        "tender_reference_number",
        "tender_title",
        "organization_chain",
        "published_date",
        "award_date",
        "estimated_value",
        "awarded_value",
        "bid_ratio",
    ]
    completeness = pd.DataFrame(
        {
            "present_in_file": [field in data for field in fields],
            "non_missing": [
                int(data[field].notna().sum()) if field in data else 0
                for field in fields
            ],
        },
        index=fields,
    )
    completeness["completeness"] = completeness["non_missing"] / max(len(data), 1)
    completeness.index.name = "field"

    report = {
        "source": str(REAL_CSV),
        "n_records": len(data),
        "n_unique_tender_ids": int(data["tender_id"].nunique()),
        "n_duplicate_tender_ids": int(data["tender_id"].duplicated().sum()),
        "records_by_year": data["year"].value_counts().sort_index().astype(int).to_dict(),
        "records_by_category": data["category"].value_counts().to_dict(),
        "usable_records": int(data["usable"].sum()),
        "flagged_extreme_ratios": int(data["flag_extreme_ratio"].sum()),
        "bid_count_available": False,
        "competition_target": "SKIPPED: screenshots do not provide total bids received",
        "date_range": {
            "award_start": str(data["award_date"].min()),
            "award_end": str(data["award_date"].max()),
        },
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_JSON.write_text(json.dumps(report, indent=2, default=str))
    completeness.to_csv(AUDIT_CSV)
    print(json.dumps(report, indent=2, default=str))
    print(completeness)


if __name__ == "__main__":
    main()

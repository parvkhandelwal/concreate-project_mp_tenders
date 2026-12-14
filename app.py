"""Streamlit demo for the real MP Tender 2024/2025 pilot."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import baselines as B
import config as C
import features as F
import models as M


@st.cache_data
def load_clean() -> pd.DataFrame:
    return pd.read_csv(
        C.CLEAN_CSV,
        parse_dates=["published_date", "award_date"],
    )


def minimum_prediction_date(clean: pd.DataFrame) -> pd.Timestamp:
    usable = clean[
        clean["usable"] & clean["bid_ratio"].notna()
    ].sort_values("award_date")
    if len(usable) < 10:
        raise ValueError("At least 10 usable real tenders are required.")
    return usable["award_date"].iloc[9] + pd.Timedelta(days=1)


@st.cache_resource
def load_model(published: pd.Timestamp) -> dict:
    clean = load_clean()
    minimum_date = minimum_prediction_date(clean)
    if published < minimum_date:
        raise ValueError(
            "Select a tender date on or after "
            f"{minimum_date.date().isoformat()}."
        )
    prior = clean[
        clean["award_date"].notna()
        & (clean["award_date"] < published)
        & (
            clean["published_date"].isna()
            | (clean["published_date"] < published)
        )
    ]
    feature_data = F.build(prior)
    train = feature_data[
        feature_data["usable"] & feature_data["bid_ratio"].notna()
    ].copy()
    train = train.sort_values("award_date").reset_index(drop=True)
    if len(train) < 10:
        raise ValueError("At least 10 prior real tenders are required.")
    _, artifacts = M.fit_predict(train, train)
    return artifacts


def user_features(
    clean: pd.DataFrame,
    category: str,
    organization: str,
    estimate: float,
    published: pd.Timestamp,
) -> pd.DataFrame:
    row = pd.DataFrame(
        {
            "tender_id": ["USER-TENDER"],
            "year": [published.year],
            "category": [category],
            "organization_chain": [organization],
            "published_date": [published],
            "award_date": [pd.NaT],
            "estimated_value": [estimate],
            "awarded_value": [np.nan],
            "bid_ratio": [np.nan],
            "usable": [True],
            "flag_extreme_ratio": [False],
            "tender_title": [""],
        }
    )
    prior = clean[
        clean["award_date"].notna()
        & (clean["award_date"] < published)
        & (
            clean["published_date"].isna()
            | (clean["published_date"] < published)
        )
    ]
    combined = pd.concat([prior, row], ignore_index=True)
    feature_data = F.build(combined)
    return feature_data.tail(1)


def predict(artifacts: dict, row: pd.DataFrame) -> tuple[float, float, float]:
    transformer = artifacts["transformer"]
    matrix = M.matrix(transformer, row[M.CATEGORICAL + M.NUMERIC])
    lower = float(artifacts["models"][0.1].predict(matrix)[0])
    middle = float(artifacts["models"][0.5].predict(matrix)[0])
    upper = float(artifacts["models"][0.9].predict(matrix)[0])
    lower -= artifacts["calibration"]
    upper += artifacts["calibration"]
    lower, middle, upper = np.sort([lower, middle, upper])
    return lower, middle, upper


def main() -> None:
    st.set_page_config(
        page_title="MP Tender Bid Intelligence",
        page_icon="📊",
        layout="wide",
    )
    clean = load_clean()
    minimum_date = minimum_prediction_date(clean)

    st.title("MP Tender Bid Intelligence")
    st.caption(
        "Real-data pilot using 2024 and 2025 MP Tender screenshots."
    )

    with st.sidebar:
        st.header("Tender details")
        category = st.selectbox(
            "Category",
            sorted(clean["category"].dropna().unique()),
        )
        organization = st.selectbox(
            "Organization / department",
            sorted(clean["organization_chain"].dropna().unique()),
        )
        estimate = st.number_input(
            "Estimated value (₹)",
            min_value=1.0,
            value=5_000_000.0,
            step=100_000.0,
        )
        published = pd.Timestamp(
            st.date_input(
                "Tender date",
                value=pd.Timestamp("2026-01-01").date(),
                min_value=minimum_date.date(),
                help=(
                    "The model needs at least 10 earlier awarded tenders. "
                    f"Earliest usable date: {minimum_date.date().isoformat()}."
                ),
            )
        )
        predict_clicked = st.button(
            "Predict tender outlook",
            type="primary",
            width="stretch",
        )

    with st.expander("What is bid ratio?", expanded=True):
        st.markdown(
            """
**Bid ratio = awarded value ÷ estimated value.**

- `1.00` means the awarded value equals the estimate.
- `0.90` means the awarded value is 90% of the estimate.
- `1.10` means the awarded value is 110% of the estimate.

This pilot predicts the lower, middle, and upper expected bid ratios.
"""
        )

    st.info(
        "Competition prediction is unavailable because the screenshots do not "
        "provide the total number of bids received."
    )

    if not predict_clicked:
        st.info("Set the tender details, then click **Predict tender outlook**.")
        return

    try:
        artifacts = load_model(published)
        row = user_features(
            clean,
            category,
            organization,
            float(estimate),
            published,
        )
        lower, middle, upper = predict(artifacts, row)
    except (ValueError, KeyError) as error:
        st.error(str(error))
        return

    st.subheader("Forecast")
    with st.container(border=True):
        columns = st.columns(3)
        columns[0].metric("Lower bid ratio", f"{lower:.2f}")
        columns[1].metric("Middle bid ratio", f"{middle:.2f}")
        columns[2].metric("Upper bid ratio", f"{upper:.2f}")

    comparable = B.comparables(
        clean,
        category,
        float(estimate),
        published,
    )
    st.subheader("Comparable tenders")
    table, chart = st.columns([3, 2], vertical_alignment="top")
    table.dataframe(
        comparable[
            [
                "tender_id",
                "published_date",
                "award_date",
                "category",
                "estimated_value",
                "awarded_value",
                "bid_ratio",
            ]
        ],
        width="stretch",
        height=320,
    )
    if comparable.empty:
        st.warning("No prior awarded tenders are available.")
    else:
        figure, axis = plt.subplots(figsize=(5, 2.8), constrained_layout=True)
        axis.hist(comparable["bid_ratio"].dropna(), bins=min(10, len(comparable)))
        axis.set_xlabel("Awarded value / estimated value")
        axis.set_ylabel("Count")
        chart.pyplot(figure, width="content")


if __name__ == "__main__":
    main()

# MP Tender Bid Intelligence Report

## 1. Project Summary

Real-data pilot using 100 MP Tender screenshots for five categories:
Bridge Works, Building Works, Irrigation, Road Works, and Water Supply.
The 2024 folder is used for training and the 2025 folder for the held-out test.

## 2. Data and Audit

The screenshots produced 100 raw rows and 94 unique tender IDs. The normalized
dataset contains 46 records from 2024 and 48 records from 2025. After cleaning,
93 records have usable estimated and awarded values.

- Tender title completeness: 80 / 94
- Organization-chain completeness: 62 / 94
- Tender-release-date completeness: 73 / 94
- Award-date completeness: 94 / 94
- Estimated-value completeness: 94 / 94
- Awarded-value completeness: 93 / 94
- Extreme bid-ratio flags: 8

The screenshots do not provide the total number of bids received, so the
competition target is skipped.

## 3. Method

The model uses:

- `bid_ratio = awarded_value / estimated_value`
- Category and organization-chain features
- Estimated value and its logarithm
- Year, month, and financial year
- 365-day category history
- 365-day organization history

The 2024 records train the model and the 2025 records are tested once. Extreme
bid ratios are flagged rather than deleted.

## 4. Results

The 2025 holdout contains 47 usable records.

| Model | MAE median | Coverage | Mean width |
|---|---:|---:|---:|
| Overall median | 0.0662 | 100.0% | 0.6042 |
| Category baseline | 0.1523 | 87.2% | 0.5338 |
| Comparable-tender baseline | 0.1253 | 87.2% | 0.2477 |
| Ridge | 0.1854 | - | - |
| LightGBM | 0.0662 | 91.5% | 0.4200 |
| Calibrated LightGBM | 0.0662 | 100.0% | 1.1598 |

The LightGBM median forecast is not more accurate than the overall median on
this small holdout. The calibrated range is conservative and much wider.

## 5. Limitations

This is a small real-data pilot, not a production forecasting system.

- The 2024 training set has only 46 usable records.
- The 2025 holdout has only 47 usable records.
- Tender-release dates are missing for 21 records.
- Organization chains are missing for 32 records.
- One awarded value is missing from the screenshots.
- The screenshots do not provide total bids received.
- OCR can introduce field-extraction errors.
- District-level data is not available.
- The model should not recommend an exact bid or predict a winning contractor.

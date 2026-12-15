# MP Tender Bid Intelligence

Real-data pilot using MP Tender Portal dataset from 2024 and 2025.

## Setup
1. `py -3.12 -m venv .venv`
2. `.venv\Scripts\python.exe -m pip install -r requirements.txt`

## Build the real dataset
```powershell
.\.venv\Scripts\python.exe extract_screenshots.py --zip "C:\path\year wise data.zip"
.\.venv\Scripts\python.exe prepare_real.py
```

## Run the model
```powershell
.\.venv\Scripts\python.exe audit.py
.\.venv\Scripts\python.exe clean.py
.\.venv\Scripts\python.exe features.py
.\.venv\Scripts\python.exe baselines.py
.\.venv\Scripts\python.exe evaluate.py
```

## Run the app
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```
The dataset has no total-bid-count field, so competition prediction is skipped.

## Model URL
https://concreate-projectmptenders-dz6zgvgyt3lbwltptvuihr.streamlit.app/

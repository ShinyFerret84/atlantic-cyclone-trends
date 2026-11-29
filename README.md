# 50-Year Evolution of North Atlantic Tropical Cyclones: Intensity Trends & Early Severity Prediction (1975–2024)

**Author:** Melinda Garren

## Project Objective
This project analyzes a 50-year continuous record of North Atlantic tropical and subtropical cyclones (1975–2024) to evaluate multi-decadal shifts in storm severity and early-stage predictability. To address autocorrelation among consecutive 6-hourly track entries, all observations are first aggregated to the **storm level** (one independent record per storm) before conducting statistical comparisons.

The analysis is structured into two tiers:
* **Primary Analysis (1975–2024):** Evaluates longitudinal changes in **storm-level peak sustained wind speed** and the **share of Category 4–5 hurricanes** between the historical baseline (1975–1999) and the modern era (2000–2024).
* **Secondary Analysis (2004–2024):** Examines the relationship between **physical storm size** (tropical-storm-force wind diameter) and **storm intensity** within the satellite-tracked 2004–2024 record, and compares baseline (Logistic Regression) vs. advanced (Random Forest) classifiers for early severity prediction.

## Dataset Source
* **Dataset:** Historical Tropical Cyclones Dataset (`storms.csv`)
* **URL:** https://www.kaggle.com/datasets/abbas829/historical-tropical-cyclones-dataset?resource=download
* **Scope:** 6-hourly North Atlantic cyclone track observations spanning 1975–2024 across 13 attributes (`name`, `year`, `month`, `day`, `hour`, `lat`, `long`, `status`, `category`, `wind`, `pressure`, `tropicalstorm_force_diameter`, `hurricane_force_diameter`).

## Repository Structure
```text
atlantic-cyclone-trends/
├── data/
│   └── storms.csv                 # Raw 6-hourly cyclone tracking dataset
├── src/
│   └── app.py                     # Interactive Streamlit report & LangChain workflow
├── figures/                       # Generated visualization PNGs
├── report/
│   └── final_report.pdf           # Exported PDF of the rendered Streamlit report
├── requirements.txt               # Python dependencies
├── .gitignore                     # Excludes API keys, cache, and local artifacts
└── README.md                      # Project documentation
# 50-Year Trends in North Atlantic Hurricanes: Strength, Size, and Early Prediction (1975 to 2024)

**Author:** Melinda Garren

## Project Objective
This project looks at 50 years of North Atlantic tropical storm and hurricane data (1975 to 2024) to see how storm strength and size have changed over time, and whether early storm conditions can help predict severe hurricanes. Because the raw dataset records updates every 6 hours, rows from the same storm depend on each other. To keep each storm independent before running statistical tests, I grouped the data by individual storm first.

The analysis is split into two parts:
* **Primary Analysis (1975 to 2024):** Compares storm-level peak wind speeds and the share of Category 4 and 5 hurricanes between an earlier period (1975 to 1999) and a more recent period (2000 to 2024).
* **Secondary Analysis (2004 to 2024):** Looks at how storm size (tropical-storm-force wind diameter) relates to storm strength using the 2004 to 2024 records, and compares Logistic Regression and Random Forest models for predicting severe storms early on.

## Dataset Source
* **Dataset:** Historical Tropical Cyclones Dataset (`storms.csv`)
* **URL:** https://www.kaggle.com/datasets/abbas829/historical-tropical-cyclones-dataset?resource=download
* **Scope:** 6-hour North Atlantic storm tracking records from 1975 to 2024 across 13 columns (`name`, `year`, `month`, `day`, `hour`, `lat`, `long`, `status`, `category`, `wind`, `pressure`, `tropicalstorm_force_diameter`, `hurricane_force_diameter`).

## Repository Structure
```text
atlantic-cyclone-trends/
├── data/
│   └── storms.csv                 # Raw 6-hour storm tracking dataset
├── src/
│   └── app.py                     # Streamlit app and LangChain + Gemini workflow
├── figures/                       # Saved PNG charts from the analysis
├── report/
│   └── final_report.pdf           # PDF export of the finished Streamlit report
├── requirements.txt               # Required Python packages
├── .gitignore                     # Keeps API keys and cache files off GitHub
└── README.md                      # Project overview and setup steps
```

## Instructions for Running the Code

1. **Clone this repository and open the project folder:**
   ```bash
   git clone https://github.com/<your-username>/atlantic-cyclone-trends.git
   cd atlantic-cyclone-trends
   ```

2. **Install the required Python packages:**
   *(If you are on Windows in VS Code and PowerShell blocks scripts, switch your terminal to **Command Prompt** first.)*
   ```bash
   pip install -r requirements.txt
   ```

3. **Set your Gemini API key as an environment variable:**
   * **Windows Command Prompt:**
     ```cmd
     set GOOGLE_API_KEY=your-api-key-here
     ```
   * **Windows PowerShell:**
     ```powershell
     $env:GOOGLE_API_KEY="your-api-key-here"
     ```
   * **macOS / Linux:**
     ```bash
     export GOOGLE_API_KEY="your-api-key-here"
     ```

4. **Launch the Streamlit app:**
   ```bash
   streamlit run src/app.py
   ```
   Your default browser will open at `http://localhost:8501`. When you are finished, press `Ctrl + C` in the terminal to stop the app.
<div align="center">

# 📊 Google Play Store Analytics

**Exploratory Data Analysis & Feature Engineering**

Discover what app ratings, reviews, pricing and installation data can tell us.

![Python](https://img.shields.io/badge/Python-3-3776AB?style=flat-square&logo=python&logoColor=white) ![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?style=flat-square&logo=pandas&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat-square&logo=jupyter&logoColor=white) ![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-2D8D8D?style=flat-square) ![CSV](https://img.shields.io/badge/Dataset-CSV-22A06B?style=flat-square)

`Skill Lab • Milestone 2 • Individual Assignment`

[Explore the notebook](PlayStore_EDA.ipynb) · [Dataset source](https://raw.githubusercontent.com/krishnaik06/playstore-Dataset/main/googleplaystore.csv) · [How to run](#quick-start)

</div>

---

## Project at a glance

This project turns raw Google Play Store app data into meaningful information using Python. It investigates app popularity, user ratings, pricing, categories and update activity through data cleaning, statistical analysis and visualization.

| 13 original attributes | 14 engineered features | 10 visualizations | 12 computed insights |
| :---: | :---: | :---: | :---: |
| App information | New useful variables | Visual analysis | Data-driven observations |

**The goal:** Understand the dataset, identify quality issues, uncover patterns and produce a clean, enriched CSV for further analysis.

## What questions does this project answer?

- Which categories contain the most app records?
- How do ratings differ between free and paid apps?
- How are review counts related to reported installation thresholds?
- Are there unusual prices, missing ratings or duplicate records?
- How can existing app information be transformed into useful new features?

## Dataset

**Source:** [Google Play Store CSV (instructor-provided)](https://raw.githubusercontent.com/krishnaik06/playstore-Dataset/main/googleplaystore.csv)

**Domain:** Mobile applications · **Format:** CSV · **Time period:** Historical snapshot, mainly 2018; not live Play Store data.

| Attribute | Meaning |
| --- | --- |
| `App`, `Category`, `Genres` | App name, store category and genre labels |
| `Rating`, `Reviews` | Average user rating and review count |
| `Installs`, `Size` | Reported install threshold and app size |
| `Type`, `Price` | Free/paid classification and USD price |
| `Content Rating` | Intended audience classification |
| `Last Updated` | Last recorded update date |
| `Current Ver`, `Android Ver` | App version and Android compatibility |

## How it works

```mermaid
flowchart LR
    A[Raw CSV] --> B[Inspect & Clean]
    B --> C[EDA & Graphs]
    C --> D[Feature Engineering]
    D --> E[Validate & Export]
```

| Stage | What the code does |
| --- | --- |
| **01 · Understand** | Loads data, inspects rows, columns, types, sample records and memory usage. |
| **02 · Clean** | Removes exact duplicates and invalid essential records; parses numeric fields and dates; keeps unknown ratings and sizes missing; flags potential outliers using IQR. |
| **03 · Explore** | Calculates descriptive statistics and analyses individual variables, pairs of variables and multiple variables together. |
| **04 · Transform** | Creates 14 date, numerical, categorical and group-based features. |
| **05 · Validate & export** | Checks feature types, missing values and valid ranges; saves CSV, charts and computed observations. |

## Exploratory Data Analysis

| Analysis | Visualizations |
| --- | --- |
| Data quality | Missing-value chart, paid-app price box plot |
| Univariate (one variable) | Rating histogram, top categories, free vs paid counts, update-year chart |
| Bivariate (two variables) | Rating by app type box plot |
| Multivariate (multiple variables) | Log-scale reviews vs installs by type, Spearman correlation heatmap, mean rating by category and type |

All 10 charts are saved as PNG files in `outputs/` when the analysis runs. The charts support the 12 computed observations, alongside the numerical summaries.

## Feature engineering

<details>
<summary><strong>Explore all 14 new features and their purpose</strong></summary>

| Engineered feature | Why it is useful |
| --- | --- |
| `Update_Year` | Compare historical update activity by year. |
| `Update_Month` | Explore monthly update patterns. |
| `Update_Weekday` | Identify common update weekdays. |
| `Days_Since_Update` | Measure freshness relative to the latest date in the dataset. |
| `Log_Installs` | Compress widely varying installation thresholds using log(1 + installs). |
| `Log_Reviews` | Compress widely varying review counts using log(1 + reviews). |
| `Reviews_Per_1000_Install_Threshold` | Compare review activity relative to reported installation thresholds; undefined at zero installs. |
| `Install_Band` | Group installation thresholds into readable popularity ranges. |
| `Rating_Band` | Group app ratings into low, fair, good and excellent. |
| `Size_Band` | Group known app sizes into small, medium and large. |
| `Category_Record_Count` | Measure the number of records in each category. |
| `Category_Mean_Rating` | Establish a category-level rating benchmark. |
| `Rating_vs_Category` | Compare an app's rating with its category average. |
| `Genre_Count` | Count the number of genre labels assigned to an app. |

</details>

**Simple example:** An app with a rating of `4.8`, reported installs of `100,000+` and `5,000` reviews can be described using these new features:

| Rating band | Install band | Reviews per 1,000 install threshold |
| :---: | :---: | :---: |
| Excellent | 100K–999K | 50 |

*Illustrative calculation, not a finding from the dataset. Installs are reported thresholds, not exact download counts.*

Feature validation checks data types, null counts, unique values, rating ranges, non-negative values and absence of infinite numeric values. The exported features make raw data easier to compare and interpret.

## Findings and dimensions

> **Execution status:** Run the notebook on the original CSV to calculate the actual results. The analysis code automatically replaces this section with the original and final dimensions and 12 data-supported observations when this README is present in the working directory. Actual results have not yet been verified against the source CSV.

## Limitations and conclusion

This is descriptive analysis of historical app records, not a live market report or a prediction model. Installation figures are lower-bound buckets; unknown ratings and device-dependent sizes are retained as missing. Repeated app names are not automatically deleted because names are not unique IDs. IQR outliers are flagged rather than blindly removed, and correlation does not prove causation.

Category-level features and rating comparisons help place each app in context. If these features are later used for prediction, rating-derived features must not be used to predict ratings, category aggregates must be fitted on training data only (out-of-fold for target aggregates), and the date reference must be fixed at prediction time.

## Quick start

### Option 1 · Google Colab (no local installation)

1. Open [Google Colab](https://colab.research.google.com/).
2. Upload `PlayStore_EDA.ipynb` using **File → Upload notebook**.
3. Upload `README.md` and `googleplaystore.csv` to the Colab working directory if available. If the CSV is absent, the code downloads it from the source.
4. Select **Runtime → Run all** and review the graphs and findings.
5. Download the generated files from the Colab Files panel. Include the original CSV and the updated README in your repository.

### Option 2 · Run locally

Download or clone the repository, open a terminal in its folder, and run:

```bash
python -m pip install -r requirements.txt
python analysis.py
```

The script preserves the original CSV and generates the processed dataset, charts, statistics and observations in the project directory.

## Repository structure

```text
USN_SECTION/
├── PlayStore_EDA.ipynb             # Main notebook
├── analysis.py                     # Script alternative
├── requirements.txt                # Python dependencies
├── README.md                       # Project guide
├── googleplaystore.csv             # Original dataset
├── googleplaystore_processed.csv   # Generated enriched dataset
└── outputs/                        # Generated analysis outputs
    ├── 01_missing.png ... 10_update_year.png
    ├── missing_before.csv
    ├── missing_after.csv
    ├── numeric_summary.csv
    ├── categorical_summary.csv
    ├── outlier_counts.csv
    ├── feature_validation.csv
    └── insights.md
```

*The CSV files and `outputs/` must be available after running the project; the structure above describes the expected final repository.*

---

<div align="center">

**Raw data → Clear insights → Meaningful features**

Built for Skill Lab · Milestone 2 · Exploratory Data Analysis & Feature Engineering

</div>

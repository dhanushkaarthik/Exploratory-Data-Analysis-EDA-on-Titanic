# CodeAlpha – Project 01: Exploratory Data Analysis (EDA) on Titanic

## Project overview
This beginner-level project uses Pandas to inspect, clean, group, and summarize the classic Titanic passenger dataset. It follows the supplied learner guide: write three questions first; inspect with `shape`, `head()`, `info()`, and `describe()`; inspect missing values and duplicates; explain cleaning decisions; compare survival by sex, passenger class, and age band; and write numerical findings.

## Three questions
1. Did women survive at a higher rate than men?
2. Did passenger ticket class relate to survival?
3. Was age group associated with survival?

## Dataset
The project loads the Titanic dataset using `seaborn.load_dataset("titanic")`. The first run may need an internet connection to retrieve the dataset. The data describes passengers aboard the Titanic and includes survival, sex, age, passenger class, embarkation, and other fields.

## Cleaning decisions
- Age: fill missing values using the median age for the same passenger class and sex. If any age values remain missing, use the cleaned column's overall median as a fallback.
- Deck: drop this column because the learner guide identifies it as mostly empty; assigning guessed deck values would be misleading.
- Embarked: fill missing categorical values using the mode (most frequent category).
- Duplicates: count exact duplicate rows. Remove only exact duplicates if present; do not remove passengers merely because some attributes match.
- Types: convert relevant grouping fields to categorical types.
- Age bands: create Child, Teen, Adult, Middle-aged, and Senior groups using `pd.cut`.

## Requirements
Python 3.10+.

Install:
```bash
python -m pip install -r requirements.txt
```

## Run the analysis
```bash
python analysis.py
```

## Open the notebook
```bash
jupyter notebook notebooks/Titanic_EDA.ipynb
```
Run all cells from top to bottom. The notebook contains the full analysis and creates the cleaned dataset and group summary CSV files in `outputs/`.

## Project structure
```text
CodeAlpha_Task2_Titanic_EDA/
├── analysis.py
├── requirements.txt
├── README.md
├── TASK2_REPORT.pdf
├── THREE_FINDINGS_SUMMARY.md
├── notebooks/
│   └── Titanic_EDA.ipynb
└── outputs/
    └── (generated CSV outputs after execution)
```

## Important
The analysis is computed from the dataset at runtime. Do not copy example numbers from elsewhere or claim the notebook has run on your computer until you execute all cells successfully. The dataset is provided by Seaborn's educational dataset collection. Refer to its source and terms before redistributing the raw data.

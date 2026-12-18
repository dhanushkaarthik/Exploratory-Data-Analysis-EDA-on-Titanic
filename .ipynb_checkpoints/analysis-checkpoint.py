"""
CodeAlpha / Data Science & AI - Project 01
Exploratory Data Analysis (EDA) on the Titanic dataset.

Run:
    python -m pip install -r requirements.txt
    python analysis.py

The dataset is loaded using seaborn's public Titanic dataset loader.
An internet connection may be required on the first run.
"""
from pathlib import Path
import pandas as pd
import seaborn as sns

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

QUESTIONS = [
    "Did women survive at a higher rate than men?",
    "Did passenger ticket class relate to survival?",
    "Was age group associated with survival?"
]

def load_data():
    """Load the Titanic dataset supplied by Seaborn."""
    df = sns.load_dataset("titanic")
    return df

def inspect_data(df):
    print("\nTHREE QUESTIONS")
    for i, question in enumerate(QUESTIONS, 1):
        print(f"{i}. {question}")

    print("\nSHAPE:", df.shape)
    print("\nFIRST FIVE ROWS:\n", df.head())
    print("\nDATAFRAME INFO:")
    df.info()
    print("\nDESCRIPTIVE STATISTICS:\n", df.describe(include="all").T)
    print("\nMISSING VALUES:\n", df.isna().sum())
    print("\nEXACT DUPLICATE ROWS:", df.duplicated().sum())

def clean_data(df):
    """Apply the cleaning decisions described in the project report."""
    clean = df.copy()

    # Fill age using the median of passengers with the same class and sex.
    age_group_median = clean.groupby(["pclass", "sex"], observed=True)["age"].transform("median")
    clean["age"] = clean["age"].fillna(age_group_median)
    # Fallback only if any age values remain missing after group medians.
    clean["age"] = clean["age"].fillna(clean["age"].median())

    # Deck is highly incomplete; drop it rather than inventing deck values.
    if "deck" in clean.columns:
        clean = clean.drop(columns=["deck"])

    # Embarked is categorical; fill missing entries with its most frequent category.
    if "embarked" in clean.columns and clean["embarked"].isna().any():
        clean["embarked"] = clean["embarked"].fillna(clean["embarked"].mode()[0])

    # Report duplicates. Remove only exact duplicate rows, if any, and record the count.
    duplicate_count = int(clean.duplicated().sum())
    if duplicate_count:
        clean = clean.drop_duplicates().copy()

    # Set appropriate categorical types for grouping variables.
    for col in ["sex", "embarked", "class", "who", "adult_male", "alone"]:
        if col in clean.columns:
            clean[col] = clean[col].astype("category")

    clean["age_band"] = pd.cut(
        clean["age"],
        bins=[0, 12, 18, 40, 60, 100],
        labels=["Child", "Teen", "Adult", "Middle-aged", "Senior"],
        include_lowest=True
    )
    return clean, duplicate_count

def summarize(clean):
    print("\nSURVIVAL RATE BY SEX:")
    by_sex = clean.groupby("sex", observed=True)["survived"].agg(["mean", "count"])
    print(by_sex.round(3))

    print("\nSURVIVAL RATE BY PASSENGER CLASS:")
    by_class = clean.groupby("pclass", observed=True)["survived"].agg(["mean", "count"])
    print(by_class.round(3))

    print("\nSURVIVAL RATE BY AGE BAND:")
    by_age = clean.groupby("age_band", observed=True)["survived"].agg(["mean", "count"])
    print(by_age.round(3))

    female_rate = clean.loc[clean["sex"] == "female", "survived"].mean()
    male_rate = clean.loc[clean["sex"] == "male", "survived"].mean()
    class_rates = clean.groupby("pclass", observed=True)["survived"].mean()
    age_rates = clean.groupby("age_band", observed=True)["survived"].mean().dropna()

    print("\nTHREE FINDINGS:")
    print(f"1. Women survived at {female_rate:.1%}, compared with {male_rate:.1%} for men.")
    print(f"2. Passenger class survival rates were: " +
          ", ".join(f"Class {int(k)}: {v:.1%}" for k, v in class_rates.items()) + ".")
    print(f"3. Survival by age band: " +
          ", ".join(f"{k}: {v:.1%}" for k, v in age_rates.items()) + ".")

    return by_sex, by_class, by_age

def main():
    raw = load_data()
    inspect_data(raw)
    clean, duplicate_count = clean_data(raw)
    print(f"\nExact duplicate rows found during cleaning: {duplicate_count}")
    print("\nMISSING VALUES AFTER CLEANING:\n", clean.isna().sum())

    by_sex, by_class, by_age = summarize(clean)
    clean.to_csv(OUTPUT_DIR / "titanic_cleaned.csv", index=False)
    by_sex.to_csv(OUTPUT_DIR / "survival_by_sex.csv")
    by_class.to_csv(OUTPUT_DIR / "survival_by_class.csv")
    by_age.to_csv(OUTPUT_DIR / "survival_by_age_band.csv")
    print("\nSaved cleaned data and group summaries in the outputs/ folder.")

if __name__ == "__main__":
    main()

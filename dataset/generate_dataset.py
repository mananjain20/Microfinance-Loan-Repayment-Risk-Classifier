"""
Case Study No. 136: Microfinance Loan Repayment Risk Classifier
Step 1: Synthetic Dataset Generation

This script creates a reproducible synthetic dataset of 800 fictional
microfinance borrowers and saves it to dataset/borrowers.csv.
"""

import numpy as np
import pandas as pd

# Fixed random seed so the dataset is 100% reproducible
RANDOM_SEED = 42
NUM_BORROWERS = 800
OUTPUT_PATH = "dataset/borrowers.csv"


def assign_repayment_class(row, rng):
    """
    Calculate a simple, explainable risk score for a borrower and map it
    to 'Low Risk', 'Medium Risk', or 'High Risk'.

    Higher score = higher repayment risk.
    """
    score = 0

    # 1. Past late payments (strongest risk indicator)
    if row["past_late_payments"] == 0:
        score += 0
    elif row["past_late_payments"] <= 2:
        score += 2
    elif row["past_late_payments"] <= 4:
        score += 4
    else:
        score += 6

    # 2. Monthly income (strong protective factor)
    if row["monthly_income"] < 10000:
        score += 3
    elif row["monthly_income"] < 20000:
        score += 1
    else:
        score += 0

    # 3. Loan cycle (more completed cycles slightly reduce risk)
    if row["loan_cycle"] == 1:
        score += 1
    elif row["loan_cycle"] >= 4:
        score -= 1

    # 4. Group guarantee (having a group guarantee reduces risk)
    if row["group_guarantee"] == 0:
        score += 1
    else:
        score -= 1

    # Small random variation (-1, 0, or +1) to reflect real-world noise
    score += int(rng.choice([-1, 0, 0, 0, 1]))

    # Map final risk score to repayment class
    if score <= 1:
        return "Low Risk"
    elif score <= 4:
        return "Medium Risk"
    else:
        return "High Risk"


def generate_borrowers_dataset(num_rows=NUM_BORROWERS, seed=RANDOM_SEED):
    """Generate a synthetic DataFrame of fictional borrowers."""
    rng = np.random.default_rng(seed)

    records = []
    seen_features = set()

    # Generate unique borrower feature combinations
    while len(records) < num_rows:
        monthly_income = int(rng.integers(4000, 35001))
        loan_cycle = int(rng.integers(1, 7))
        group_guarantee = int(rng.choice([0, 1], p=[0.35, 0.65]))
        past_late_payments = int(
            rng.choice(
                [0, 1, 2, 3, 4, 5, 6, 7, 8],
                p=[0.28, 0.20, 0.16, 0.12, 0.09, 0.06, 0.04, 0.03, 0.02],
            )
        )

        feature_key = (
            monthly_income,
            loan_cycle,
            group_guarantee,
            past_late_payments,
        )
        if feature_key in seen_features:
            continue

        seen_features.add(feature_key)
        records.append(
            {
                "monthly_income": monthly_income,
                "loan_cycle": loan_cycle,
                "group_guarantee": group_guarantee,
                "past_late_payments": past_late_payments,
            }
        )

    df = pd.DataFrame(records)
    df["repayment_class"] = df.apply(
        lambda row: assign_repayment_class(row, rng), axis=1
    )
    return df


def verify_dataset(df):
    """Run basic data quality checks on the generated dataset."""
    print("=== Dataset Verification ===")
    print(f"Shape (rows, columns): {df.shape}")
    assert len(df) == NUM_BORROWERS, f"Expected {NUM_BORROWERS} rows, got {len(df)}"

    missing = df.isnull().sum()
    print("\nMissing values per column:")
    print(missing)
    assert missing.sum() == 0, "Dataset contains missing values!"

    duplicates = int(df.duplicated().sum())
    print(f"\nDuplicate records: {duplicates}")
    assert duplicates == 0, "Dataset contains duplicate records!"

    print("\nRepayment class distribution:")
    print(df["repayment_class"].value_counts())
    print("\nRepayment class percentages:")
    print((df["repayment_class"].value_counts(normalize=True) * 100).round(2))

    # Valid value checks
    assert df["monthly_income"].between(4000, 35000).all()
    assert df["loan_cycle"].between(1, 6).all()
    assert set(df["group_guarantee"].unique()).issubset({0, 1})
    assert df["past_late_payments"].between(0, 8).all()
    assert set(df["repayment_class"].unique()) == {
        "Low Risk",
        "Medium Risk",
        "High Risk",
    }

    print("\nNumeric feature summary:")
    print(df.describe().round(2))
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nAll validation checks passed successfully!")


if __name__ == "__main__":
    borrowers_df = generate_borrowers_dataset()
    borrowers_df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved dataset to {OUTPUT_PATH}\n")
    verify_dataset(borrowers_df)

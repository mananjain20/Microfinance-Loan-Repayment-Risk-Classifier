# Microfinance Loan Repayment Risk Classifier (Case Study No. 136)

**Course:** Machine Learning Fundamentals — Module V: Supervised Learning (Classification | CO3)  
**Student:** Manan Jain | **Roll No:** 150096725166 | **Cohort:** Sam Altman  
**Live Streamlit App:** [https://microfinance-loan-repayment-risk-classifier-mnxbrwn8ahdbpvhom3.streamlit.app/](https://microfinance-loan-repayment-risk-classifier-mnxbrwn8ahdbpvhom3.streamlit.app/)

---

## Project Overview
This project builds an explainable **Decision Tree Classifier** to categorize microfinance borrowers into **Low Risk**, **Medium Risk**, or **High Risk** based on four borrower features. It is designed as a **decision-support tool** to help field officers prioritize follow-up visits—not as an automated system for approving or denying loans.

---

## Project Structure

```text
├── .streamlit/
│   └── config.toml                                 # Streamlit light theme configuration
├── Documentation/
│   ├── Case_Study_136_Microfinance_Loan_Risk.pptx  # 6-slide project presentation
│   ├── Case_Study_136_Project_Report.pdf           # Full project report
│   └── fairness_report Machine Learning .pdf       # Half-page fairness & responsible-use report
├── app/
│   └── app.py                                      # Streamlit Loan Repayment Risk Checker
├── dataset/
│   ├── borrowers.csv                               # Synthetic dataset (800 borrowers, 5 columns)
│   └── generate_dataset.py                         # Reproducible dataset generation script (seed=42)
├── model/
│   └── decision_tree_model.pkl                     # Saved DecisionTreeClassifier (max_depth=4)
├── notebook/
│   └── loan_risk_analysis.ipynb                    # EDA, depth 2–5 comparison, and model export
└── requirements.txt                                # Python dependencies for Streamlit Cloud
```

---

## Dataset & Model Summary
- **Dataset:** `800` synthetic borrowers (`RANDOM_SEED = 42`), `0` missing values, `0` duplicates.
- **Features:** `monthly_income`, `loan_cycle`, `group_guarantee` (`0`/`1`), `past_late_payments`.
- **Target Classes (`repayment_class`):** `Medium Risk` (`314` / `39.25%`), `Low Risk` (`288` / `36.00%`), `High Risk` (`198` / `24.75%`).
- **Train/Test Split:** Stratified 80:20 split (`640` training / `160` testing, `random_state=42`).
- **Depth Comparison (Test Accuracy):**
  - `max_depth=2`: `65.62%` (`4` leaves)
  - `max_depth=3`: `71.25%` (`8` leaves)
  - `max_depth=4` (**Selected**): `76.25%` (`16` leaves)
  - `max_depth=5`: `81.87%` (`28` leaves)
- **Why `max_depth=4`:** Balances strong test accuracy (`76.25%`) with a compact, auditable 16-leaf rule structure.

---

## How to Run Locally

1. **Generate the dataset (optional, already included):**
   ```bash
   /usr/bin/python3 dataset/generate_dataset.py
   ```

2. **Launch the Streamlit application:**
   ```bash
   /usr/bin/python3 -m streamlit run app/app.py
   ```

*(Note: The `76.25%` accuracy shown in the app is overall test-set accuracy across the 160-borrower evaluation split, not individual prediction confidence.)*

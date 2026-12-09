"""
Case Study No. 136: Microfinance Loan Repayment Risk Classifier
Step 4: Streamlit Web Application

This beginner-friendly Streamlit app loads the saved Decision Tree model
(model/decision_tree_model.pkl) and predicts whether a borrower is
Low Risk, Medium Risk, or High Risk, while showing the exact decision rules.
"""

import os
import pickle
import pandas as pd
import streamlit as st
from sklearn.tree import export_text

# Exact feature order used when training the model
FEATURE_COLUMNS = [
    "monthly_income",
    "loan_cycle",
    "group_guarantee",
    "past_late_payments",
]

FEATURE_LABELS = {
    "monthly_income": "Monthly Income",
    "loan_cycle": "Loan Cycle",
    "group_guarantee": "Group Guarantee",
    "past_late_payments": "Past Late Payments",
}

# Overall test accuracy observed on the 160-borrower test set in the notebook
MODEL_TEST_ACCURACY = 0.7625

# Reference palette: Chambray, Espresso, Glacier, Bisque, Clay
CHAMBRAY = "#79A3C3"
ESPRESSO = "#3A2119"
GLACIER = "#D2E2EC"
BISQUE = "#EBCDB7"
CLAY = "#957662"

RISK_STYLE = {
    "Low Risk": {"solid": "#5F8A6B", "tint": "#E4EEE6", "ink": "#2F5238"},
    "Medium Risk": {"solid": "#C08A45", "tint": "#F6EAD8", "ink": "#7A4E14"},
    "High Risk": {"solid": "#A4483A", "tint": "#F3DEDA", "ink": "#7A2C21"},
}

CUSTOM_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,500;0,600;1,500;1,600&family=Inter:wght@400;500;600;700&display=swap');

:root {{
    --chambray: {CHAMBRAY};
    --espresso: {ESPRESSO};
    --glacier: {GLACIER};
    --bisque: {BISQUE};
    --clay: {CLAY};
    --paper: #F7F4F1;
    --card: #FFFFFF;
    --line: #E6DDD5;
    --muted: #6E5A4F;
}}

/* ---------- Page ---------- */
.stApp {{
    background: linear-gradient(180deg, #EEF4F8 0%, var(--paper) 420px);
    color: var(--espresso);
    font-family: 'Inter', sans-serif;
}}
header[data-testid="stHeader"] {{
    background: transparent !important;
}}
.block-container {{
    padding-top: 2.6rem !important;
    padding-bottom: 3rem;
    max-width: 960px;
}}
p, label, li, .stMarkdown, .stMarkdown p {{
    color: var(--espresso) !important;
    font-family: 'Inter', sans-serif;
    line-height: 1.55;
}}
h1, h2, h3 {{
    font-family: 'Cormorant Garamond', serif !important;
    font-style: italic;
    font-weight: 600 !important;
    color: var(--espresso) !important;
    letter-spacing: -0.01em;
}}
h3 {{
    font-size: 1.55rem !important;
    margin: 0.1rem 0 0.6rem 0 !important;
}}

/* ---------- Hero ---------- */
.hero {{
    background: var(--espresso);
    border-radius: 26px;
    padding: 1.9rem 2.1rem 1.7rem 2.1rem;
    margin-bottom: 1.1rem;
    position: relative;
    overflow: hidden;
}}
.hero::after {{
    content: "";
    position: absolute;
    right: -60px;
    top: -60px;
    width: 220px;
    height: 220px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(121,163,195,0.45), rgba(121,163,195,0) 70%);
}}
.hero-title {{
    font-family: 'Cormorant Garamond', serif;
    font-style: italic;
    font-weight: 600;
    font-size: 2.55rem;
    line-height: 1.05;
    color: #FFFFFF;
    margin: 0 0 0.55rem 0;
}}
.hero-sub {{
    color: var(--glacier) !important;
    line-height: 1.5;
    font-size: 0.95rem;
    max-width: 620px;
    margin: 0;
}}

/* ---------- Stat strip ---------- */
.stat-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0.7rem;
    margin-bottom: 1.3rem;
}}
.stat {{
    border-radius: 18px;
    padding: 0.85rem 1rem;
}}
.stat-value {{
    font-family: 'Cormorant Garamond', serif;
    font-style: italic;
    font-weight: 600;
    font-size: 1.75rem;
    line-height: 1.1;
}}
.stat-label {{
    font-size: 0.66rem;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    font-weight: 600;
    margin-top: 0.15rem;
}}
.stat-chambray {{ background: var(--chambray); color: #FFFFFF; }}
.stat-glacier  {{ background: var(--glacier);  color: var(--espresso); }}
.stat-bisque   {{ background: var(--bisque);   color: var(--espresso); }}
.stat-clay     {{ background: var(--clay);     color: #FFFFFF; }}
@media (max-width: 700px) {{
    .stat-grid {{ grid-template-columns: repeat(2, 1fr); }}
}}

.footnote {{
    font-size: 0.8rem !important;
    color: var(--muted) !important;
    margin: -0.6rem 0 1.2rem 0.2rem;
}}

/* ---------- Cards ---------- */
div[data-testid="stVerticalBlockBorderWrapper"] {{
    background: var(--card);
    border: 1px solid var(--line) !important;
    border-radius: 22px !important;
    box-shadow: 0 6px 24px rgba(58, 33, 25, 0.05);
    padding: 1.2rem 1.35rem !important;
    margin-bottom: 1rem;
}}

/* ---------- Inputs ---------- */
div[data-testid="stNumberInput"] label p {{
    font-size: 0.72rem !important;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    font-weight: 600 !important;
    color: var(--muted) !important;
}}
div[data-testid="stNumberInput"] input {{
    background: #FBF8F6 !important;
    color: var(--espresso) !important;
    border-radius: 12px !important;
    font-weight: 600;
}}
div[data-testid="stNumberInputContainer"],
div[data-testid="stNumberInput"] div[data-baseweb="input"] {{
    border-radius: 12px !important;
    border-color: var(--line) !important;
    background: #FBF8F6 !important;
}}
div[data-testid="stNumberInput"] button {{
    background: var(--glacier) !important;
    color: var(--espresso) !important;
}}
div[data-testid="stNumberInput"] button:hover {{
    background: var(--chambray) !important;
    color: #FFFFFF !important;
}}
div[data-testid="stCheckbox"] {{
    padding-top: 0.35rem;
    padding-bottom: 0.35rem;
}}
div[data-testid="stCheckbox"] label span {{
    color: var(--espresso) !important;
    font-weight: 500;
}}

/* ---------- Primary Button ---------- */
div.stButton > button {{
    background: var(--espresso) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 999px !important;
    padding: 0.62rem 1.4rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.02em;
    width: 100%;
    transition: background 0.2s ease, transform 0.1s ease;
}}
div.stButton > button p,
div.stButton > button span {{
    color: #FFFFFF !important;
}}
div.stButton > button:hover {{
    background: var(--clay) !important;
}}

/* ---------- Result card ---------- */
.result {{
    border-radius: 22px;
    padding: 1.3rem 1.5rem;
    margin: 0.1rem 0 1rem 0;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 1rem;
    flex-wrap: wrap;
}}
.result-caption {{
    font-size: 0.7rem;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    font-weight: 600;
    opacity: 0.88;
}}
.result-class {{
    font-family: 'Cormorant Garamond', serif;
    font-style: italic;
    font-weight: 600;
    font-size: 2.25rem;
    line-height: 1.05;
}}
.result-note {{
    font-size: 0.85rem;
    max-width: 310px;
}}
.badge {{
    display: inline-block;
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    border: 1px solid currentColor;
    white-space: nowrap;
}}

/* ---------- Rule path ---------- */
.path-step {{
    display: flex;
    align-items: center;
    gap: 0.8rem;
    padding: 0.65rem 0.85rem;
    border-radius: 14px;
    background: #FBF8F6;
    border: 1px solid var(--line);
    margin-bottom: 0.45rem;
}}
.path-num {{
    flex: 0 0 auto;
    width: 28px;
    height: 28px;
    border-radius: 50%;
    background: var(--chambray);
    color: #FFFFFF;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    font-size: 0.8rem;
}}
.path-rule {{
    flex: 1 1 auto;
    min-width: 0;
    font-size: 0.92rem;
}}
.path-rule code {{
    background: var(--glacier) !important;
    color: var(--espresso) !important;
    border: none;
    border-radius: 6px;
    padding: 0.1rem 0.4rem;
}}
.path-val {{
    font-size: 0.78rem;
    color: var(--muted);
}}
.path-arrow {{
    text-align: center;
    color: var(--clay);
    font-size: 0.8rem;
    margin: -0.2rem 0 0.25rem 0;
}}

/* ---------- Info panel ---------- */
.panel {{
    border-radius: 18px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.8rem;
    font-size: 0.92rem;
}}
.panel-glacier {{
    background: var(--glacier);
}}
.panel-title {{
    font-family: 'Cormorant Garamond', serif;
    font-style: italic;
    font-weight: 600;
    font-size: 1.3rem;
    margin-bottom: 0.25rem;
}}

/* ---------- Misc ---------- */
div[data-testid="stAlert"] {{
    border-radius: 14px;
}}
div[data-testid="stExpander"] {{
    background: #FFFFFF;
    border: 1px solid var(--line);
    border-radius: 18px;
    margin-top: 0.5rem;
}}
div[data-testid="stExpander"] summary p {{
    font-weight: 600 !important;
    color: var(--espresso) !important;
}}
div[data-testid="stCodeBlock"] pre {{
    background: #FBF8F6 !important;
    color: var(--espresso) !important;
    border: 1px solid var(--line);
    border-radius: 14px;
}}
</style>
"""


def html(markup):
    """Render raw HTML. Lines are stripped so Markdown never treats them as code."""
    clean = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(clean, unsafe_allow_html=True)


@st.cache_resource
def load_trained_model():
    """Load the saved DecisionTreeClassifier from model/decision_tree_model.pkl."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(base_dir, "model", "decision_tree_model.pkl")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Saved model not found at: {model_path}")

    with open(model_path, "rb") as file:
        model = pickle.load(file)
    return model


def get_decision_rule_path(model, input_df, feature_names):
    """
    Trace the exact path a borrower takes through the trained Decision Tree.
    Reads conditions directly from model.tree_ without hardcoding any rules.
    """
    tree = model.tree_
    node_indicator = model.decision_path(input_df)
    node_ids = node_indicator.indices[
        node_indicator.indptr[0] : node_indicator.indptr[1]
    ]

    steps = []
    for node_id in node_ids:
        # Check if this node is an internal decision node (not a leaf)
        if tree.children_left[node_id] != tree.children_right[node_id]:
            feature_idx = tree.feature[node_id]
            feature_name = feature_names[feature_idx]
            threshold = tree.threshold[node_id]
            borrower_val = input_df.iloc[0, feature_idx]

            operator = "<=" if borrower_val <= threshold else ">"
            steps.append(
                {
                    "feature": feature_name,
                    "operator": operator,
                    "threshold": threshold,
                    "value": borrower_val,
                }
            )

    predicted_class = model.predict(input_df)[0]
    return steps, predicted_class


def validate_inputs(monthly_income, loan_cycle, past_late_payments):
    """Run basic input validation and return any errors or range warnings."""
    errors = []
    warnings = []

    if monthly_income <= 0:
        errors.append("Monthly income must be greater than 0.")
    if loan_cycle < 1:
        errors.append("Loan cycle must be at least 1.")
    if past_late_payments < 0:
        errors.append("Past late payments cannot be negative.")

    # Inform the user if values fall outside the synthetic training range
    if monthly_income > 0 and not (4000 <= monthly_income <= 35000):
        warnings.append(
            "Monthly income is outside the training range (4,000 to 35,000)."
        )
    if loan_cycle > 6:
        warnings.append("Loan cycle is above the training range (1 to 6).")
    if past_late_payments > 8:
        warnings.append(
            "Past late payments is above the training range (0 to 8)."
        )

    return errors, warnings


def badge(cls):
    style = RISK_STYLE[cls]
    return (
        f'<span class="badge" style="color:{style["ink"]};background:{style["tint"]};">'
        f"{cls}</span>"
    )


def render_result_card(predicted_class):
    style = RISK_STYLE[predicted_class]
    notes = {
        "Low Risk": "Routine follow-up is likely enough. Still review the borrower's context.",
        "Medium Risk": "Consider an early check-in visit to understand the borrower's situation.",
        "High Risk": "Prioritise a supportive visit. This is a signal for help, not a reason to deny credit.",
    }
    html(
        f"""
        <div class="result" style="background:{style['solid']};color:#FFFFFF;">
            <div>
                <div class="result-caption">Predicted Repayment Classification</div>
                <div class="result-class">{predicted_class}</div>
            </div>
            <div class="result-note">{notes[predicted_class]}</div>
        </div>
        """
    )


def render_rule_path(steps, predicted_class):
    parts = []
    for idx, step in enumerate(steps, start=1):
        label = FEATURE_LABELS[step["feature"]]
        parts.append(
            f"""
            <div class="path-step">
                <div class="path-num">{idx}</div>
                <div class="path-rule">
                    <code>{step['feature']} {step['operator']} {step['threshold']:.2f}</code><br>
                    <span class="path-val">{label}: {step['value']}</span>
                </div>
            </div>
            """
        )
    parts.append(
        f'<div class="path-arrow">▼</div>'
        f'<div class="path-step" style="background:{RISK_STYLE[predicted_class]["tint"]};">'
        f'<div class="path-num" style="background:{RISK_STYLE[predicted_class]["solid"]};">✓</div>'
        f'<div class="path-rule"><b>Final Outcome</b></div><div>{badge(predicted_class)}</div></div>'
    )
    html("".join(parts))


def main():
    st.set_page_config(
        page_title="Microfinance Loan Repayment Risk Checker",
        page_icon="◐",
        layout="wide",
    )
    html(CUSTOM_CSS)

    # Load the pre-trained model
    try:
        model = load_trained_model()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    # Hero Header
    html(
        """
        <div class="hero">
            <div class="hero-title">Microfinance Loan Repayment Risk Checker</div>
            <div class="hero-sub">
                Evaluate borrower repayment risk and inspect the exact decision rules
                followed by the trained Decision Tree Classifier.
            </div>
        </div>
        """
    )

    # Stat strip with overall test-set accuracy and disclaimer
    html(
        f"""
        <div class="stat-grid">
            <div class="stat stat-chambray"><div class="stat-value">{MODEL_TEST_ACCURACY:.2%}</div><div class="stat-label">Test Accuracy</div></div>
            <div class="stat stat-glacier"><div class="stat-value">{model.get_depth()}</div><div class="stat-label">Tree Depth</div></div>
            <div class="stat stat-bisque"><div class="stat-value">{model.get_n_leaves()}</div><div class="stat-label">Leaf Rules</div></div>
            <div class="stat stat-clay"><div class="stat-value">{len(FEATURE_COLUMNS)}</div><div class="stat-label">Input Features</div></div>
        </div>
        <div class="footnote">
            Model Test Accuracy ({MODEL_TEST_ACCURACY:.2%}) is measured across the 160-borrower evaluation set.
            It is not the confidence or probability of an individual borrower's prediction.
        </div>
        """
    )

    left, right = st.columns([0.9, 1.1], gap="large")

    with left:
        with st.container(border=True):
            st.subheader("Borrower Details")

            monthly_income = st.number_input(
                "Monthly Income",
                min_value=0,
                max_value=100000,
                value=15000,
                step=500,
                help="Borrower's estimated monthly income (training range: 4,000 - 35,000).",
            )

            c1, c2 = st.columns(2)
            with c1:
                loan_cycle = st.number_input(
                    "Loan Cycle",
                    min_value=1,
                    max_value=20,
                    value=2,
                    step=1,
                    help="Number of loan cycles with the microfinance institution (1 = first loan).",
                )
            with c2:
                past_late_payments = st.number_input(
                    "Past Late Payments",
                    min_value=0,
                    max_value=50,
                    value=1,
                    step=1,
                    help="Total number of late payments in previous loan cycles.",
                )

            group_guarantee_checked = st.checkbox(
                "Has Group Guarantee",
                value=True,
                help="Check if the borrower is backed by a lending group guarantee.",
            )

            predict_clicked = st.button("Predict Repayment Risk")

    with right:
        if not predict_clicked:
            html(
                """
                <div class="panel panel-glacier">
                    <div class="panel-title">Ready when you are</div>
                    Enter the borrower's details and press <b>Predict Repayment Risk</b>.
                    The predicted risk class and exact decision rule path will appear here.
                </div>
                """
            )
        else:
            errors, warnings = validate_inputs(
                monthly_income, loan_cycle, past_late_payments
            )

            if errors:
                for err in errors:
                    st.error(err)
                st.stop()

            for warn in warnings:
                st.warning(warn)

            # Encode group_guarantee (1 = Yes, 0 = No) and match training column order
            group_guarantee = 1 if group_guarantee_checked else 0
            input_df = pd.DataFrame(
                [
                    {
                        "monthly_income": int(monthly_income),
                        "loan_cycle": int(loan_cycle),
                        "group_guarantee": int(group_guarantee),
                        "past_late_payments": int(past_late_payments),
                    }
                ],
                columns=FEATURE_COLUMNS,
            )

            # Extract the exact rule path and prediction from the trained tree
            rule_steps, predicted_class = get_decision_rule_path(
                model, input_df, FEATURE_COLUMNS
            )

            render_result_card(predicted_class)

            with st.container(border=True):
                st.subheader("Decision Rule Path Followed")
                st.caption(
                    "A Decision Tree makes predictions by asking a sequence of yes/no "
                    "questions. Here are the exact rules this borrower followed:"
                )
                render_rule_path(rule_steps, predicted_class)

    with st.expander("View Complete Decision Tree Rules"):
        st.write(
            "Below is the full set of rules learned by the Decision Tree "
            "model (`max_depth=4`):"
        )
        tree_rules = export_text(model, feature_names=FEATURE_COLUMNS)
        st.code(tree_rules, language="text")


if __name__ == "__main__":
    main()

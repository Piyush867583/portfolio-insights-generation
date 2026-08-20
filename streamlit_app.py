# ============================================================
# PORTFOLIO INSIGHTS GENERATION
# INSTALL:
#   pip install streamlit pandas numpy plotly scikit-learn
#               groq python-dotenv
#
# SETUP:
#   1. python EDA.py              (generates CSVs)
#   2. Add GROQ_API_KEY to .env
#   3. streamlit run streamlit_app.py
# ============================================================

import time
import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# PAGE CONFIG
st.set_page_config(
    page_title="Portfolio Insights Generation",
    layout="wide"
)

# HELPERS
## Converts a large rupee amount into Millions (M) for easier display.
def money_m(value):
    if abs(value) >= 1e9:
        return f"₹{value/1e9:.2f} B"
    elif abs(value) >= 1e6:
        return f"₹{value/1e6:.2f} M"
    elif abs(value) >= 1e5:
        return f"₹{value/1e5:.2f} L"
    else:
        return f"₹{value:,.0f}"

def delta_display(value, is_good_when_increase=True, is_percent=False):
    """
    value -> scenario - current
    is_good_when_increase=True
        Increase is GOOD (e.g. Profit)
    is_good_when_increase=False
        Increase is BAD (e.g. Default, NPA, EL)
    """
    
    increase = value >= 0
    if is_good_when_increase:
        color = "green" if increase else "red"
        arrow = "▲" if increase else "▼"
    else:
        color = "red" if increase else "green"
        arrow = "▲" if increase else "▼"

    if is_percent:
        text = f"{abs(value):.2f}%"
    else:
        text = f"Rs.{abs(value)/1e6:.2f} M"

    return f"<span style='color:{color};font-weight:bold'>{arrow} {text}</span>"


def metric_delta(value):
    sign = "+" if value >= 0 else "-"
    return f"{sign}{abs(value)/1e6:.2f} M"

## Converts a Pandas DataFrame into plain text.
def table_to_str(df_table):
    return df_table.to_string(index=False)

# GROQ CONFIG

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    st.error("GROQ_API_KEY missing")
    st.stop()

groq_client = Groq(api_key=GROQ_API_KEY)
GROQ_MODEL = ("llama-3.3-70b-versatile")  # model name

# LLM Call
def call_llm(prompt, retries=2):
    for attempt in range(retries + 1):
        try:
            completion = groq_client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are the Chief Risk Officer (CRO) of a leading Indian retail bank. "
                            "Analyze only the data provided. "
                            "Never invent numbers or assumptions. "
                            "Support conclusions using the supplied metrics. "
                            "Write in concise executive banking language suitable for Board Risk Committee reports. "
                            "Focus on credit risk, profitability, portfolio quality and practical recommendations. "
                            "Do not estimate future numerical improvements unless explicitly provided."
                        )
                    },
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3, # temperature controls creatvity
                max_tokens=800, # Roughly: 1 token ≈ 0.75 word
            )
            return {
                "success": True,
                "text": completion.choices[0].message.content
            }
        except Exception as e:
            err = str(e)
            if ("rate_limit" in err.lower() or "429" in err) and attempt < retries:
                st.warning(f"Rate limit — waiting 30s (attempt {attempt+1}/{retries})...")
                time.sleep(30)
                continue
            return {"success": False, "text": f"Groq Error: {err}"}

# LOAD DATA

@st.cache_data
def load_data():
    path = Path(__file__).parent / "sample_data.csv"
    d = pd.read_csv(path)
    if 'EL' not in d.columns:
        d['EL'] = d['PD'] * d['LGD'] * d['LoanAmount']
    return d

@st.cache_data
def load_feature_segments():
    p = Path(__file__).parent / "feature_segments.csv"
    return pd.read_csv(p) if p.exists() else None

@st.cache_data
def load_feature_importance():
    p = Path(__file__).parent / "feature_importance.csv"
    return pd.read_csv(p) if p.exists() else None

df            = load_data()
segments_df   = load_feature_segments()
importance_df = load_feature_importance()

if not os.path.exists("macro/macro_data.csv"):
    st.error("Run fetch_macro.py first.")

macro_df = pd.read_csv(
    "macro/macro_data.csv"
)

current_gdp = round(float(
    macro_df.loc[macro_df["Indicator"]=="GDP", "Value"].iloc[0]
), 1)

repo_step = 0.25
current_repo = (round(float(
            macro_df.loc[
                macro_df["Indicator"]=="RepoRate",
                "Value"
            ].iloc[0]
        ) / repo_step
    )
    * repo_step
)

current_inflation = round(float(
    macro_df.loc[macro_df["Indicator"]=="Inflation", "Value"].iloc[0]
), 1)

current_unemployment = round(float(
    macro_df.loc[macro_df["Indicator"]=="Unemployment", "Value"].iloc[0]
), 1)

# APPROVED LOANS SUBSET
approved_df = df[df['LoanApproved'] == 1].copy()

approved_df["NetProfit"] = (
    approved_df["InterestEarned"]
    - approved_df["EL"]
    + approved_df["RecoveryAmount"]
)

# ============================================================
# DYNAMIC TOP FEATURES FROM EDA OUTPUT
# ============================================================
if importance_df is not None:
    FINAL_FEATURES = (
        importance_df
        .sort_values(
            "FinalScore",
            ascending=True
        )
        .head(15)["Feature"]
        .tolist()
    )

    # remove leakage variables
    FINAL_FEATURES = [
        f for f in FINAL_FEATURES
        if f not in [
            "DefaultFlag",
            "PD",
            "LGD",
            "EL",
            "RiskScore"
        ]
    ]
else:
    FINAL_FEATURES = []

# TITLE
st.title("Portfolio Insights Generation System")
st.markdown("---")

# SIDEBAR
st.sidebar.header("Stress Testing Controls")

# Economic stress represents Inflation,GDP slowdown,Recession
st.sidebar.header("Macroeconomic Stress Scenario")

# Gross Domestic Product 
# India has historically ranged from negative/low growth during crises to 8–9% during strong expansions.
scenario_gdp = st.sidebar.slider(    
    "Scenario GDP Growth (%)",
    0.0,
    10.0,
    current_gdp,
    0.1,
    key="gdp_slider"
)
gdp_change = scenario_gdp - current_gdp

# RBI repo rate has generally stayed within this range over the last two decades.
scenario_repo = st.sidebar.slider(
    "Scenario Repo Rate (%)",
    3.0,
    9.0,
    current_repo,
    0.25,
    key="repo_slider"
)
repo_change = scenario_repo - current_repo

# Covers low inflation as well as high inflation scenarios.
scenario_inflation = st.sidebar.slider(
    "Scenario Inflation (%)",
    2.0,
    12.0,
    current_inflation,
    0.1,
    key="inflation_slider"
)
inflation_change = scenario_inflation - current_inflation

# Covers both strong and weak labour market conditions.
scenario_unemployment = st.sidebar.slider(
    "Scenario Unemployment (%)",
    2.0,
    12.0,
    current_unemployment,
    0.1,
    key="unemployment_slider"
)
unemployment_change = scenario_unemployment - current_unemployment

# Represents how much money bank recovers after default
recovery_stress = st.sidebar.slider("Recovery Efficiency",0.5, 1.5, 1.0, 0.1)

# Represents How strict underwriting becomes
credit_approval_strictness = st.sidebar.slider("Credit Approval strictness", 0.5, 1.5, 1.0, 0.1)

st.sidebar.markdown("---")
st.sidebar.header("Mitigation Controls")

# Mitigation sliders simulate actions that the bank can take to reduce risk and improve profitability.

# "What happens if the bank becomes stricter while approving risky customers?"
subprime_cutoff  = st.sidebar.slider("Subprime Risk Score Cutoff", 0, 100, 100, 5)

# "What if we improve collection efforts, recovery teams, legal recovery, and customer follow-up?"
collection_boost = st.sidebar.slider("Collection Boost", 1.0, 2.0, 1.0, 0.1)

gdp_stress = max(0, (current_gdp - scenario_gdp) / current_gdp)
repo_stress = max(0, (scenario_repo - current_repo) / current_repo)
inflation_stress = max(0, (scenario_inflation - current_inflation) / current_inflation)
unemployment_stress = max(0, (scenario_unemployment - current_unemployment) / current_unemployment)

# Calcuclating stress score
stress_score = (
      0.35 * gdp_stress
    + 0.25 * unemployment_stress
    + 0.20 * repo_stress
    + 0.20 * inflation_stress
)

stress_score = min(stress_score, 1)

if stress_score < 0.10:
    severity = "No Stress"
elif stress_score < 0.25:
    severity = "Mild"
elif stress_score < 0.45:
    severity = "Moderate"
elif stress_score < 0.65:
    severity = "High"
else:
    severity = "Severe"

st.sidebar.metric("Stress Severity",severity)

# scenario key — defined right after sliders
scenario_key = (
    gdp_change,repo_change,inflation_change,unemployment_change,
    recovery_stress,credit_approval_strictness,subprime_cutoff,collection_boost
    )

# BASELINE KPIs  —  computed on approved loans
portfolio_size = round(approved_df['LoanAmount'].sum(), 2)
default_rate   = round(approved_df['DefaultFlag'].mean() * 100, 2)
npa_rate       = round(approved_df['NPAFlag'].mean() * 100, 2)
approval_rate  = round(df['LoanApproved'].mean() * 100, 2)   
avg_risk_score = round(approved_df['RiskScore'].mean(), 2)
avg_pd         = round(approved_df['PD'].mean() * 100, 2)

avg_lgd = round(
    approved_df.loc[approved_df['DefaultFlag'] == 1, 'LGD'].mean() * 100, 2
) if approved_df['DefaultFlag'].sum() > 0 else 0.0

total_profit = round(approved_df['NetProfit'].sum(), 2)

avg_collection_eff = round(
    approved_df.loc[approved_df['DefaultFlag'] == 1, 'CollectionEfficiency'].mean() * 100, 2
) if approved_df['DefaultFlag'].sum() > 0 else 0.0

# Net Interest Margin
nim = round(
    (approved_df['InterestEarned'].sum() - approved_df['ExpectedLoss'].sum())
    / max(approved_df['LoanAmount'].sum(), 1) * 100, 2
)

total_el = round(approved_df['EL'].sum(), 2)

# EL Ratio = Total EL / Total Loan Amount (used in health score)
el_ratio = round(
    approved_df['EL'].sum() / max(approved_df['LoanAmount'].sum(), 1) * 100, 4
)

# PORTFOLIO OVERVIEW SUMMARY FOR LLM
portfolio_summary = {
    "Total Loans": f"{len(approved_df):,}",
    "Total Exposure": money_m(approved_df["LoanAmount"].sum()),
    "Default Rate (%)": round(
        approved_df["DefaultFlag"].mean()*100,
        2
    ),
    "NPA Rate (%)": round(
        approved_df["NPAFlag"].mean()*100,
        2
    ),
    "Expected Loss": money_m(round(
        total_el,
        2)
    ),
    "Average Profit": money_m(round(
        approved_df["NetProfit"].mean(),
        2)
    ),
    "Average Credit Score": round(
        approved_df["CreditScore"].mean(),
        2
    ),
    "Total Portfolio Profit": money_m(
        round(approved_df["NetProfit"].sum(), 2)
    ),
}

portfolio_summary["Expected Loss by Exposure (%)"] = round(
    approved_df["EL"].sum() /
    approved_df["LoanAmount"].sum() * 100,
    2
)

# EXECUTIVE PORTFOLIO OVERVIEW
st.subheader("Executive Portfolio Overview")
if st.button("Generate Portfolio Overview"):
    portfolio_text = "\n".join(
        [f"{k}: {v}" for k,v in portfolio_summary.items()]
    )
    prompt = f"""
You are the Chief Risk Officer (CRO) preparing an Executive Portfolio Overview for the Board Risk Committee.
Use ONLY the portfolio metrics below.
Portfolio Metrics
-----------------
{portfolio_text}

Prepare the report using EXACTLY the following sections.

## 1. Portfolio Health

Summarize:

• Total Loans
• Total Exposure
• Default Rate
• NPA Rate
• Expected Loss
• Portfolio Profit

Classify the portfolio as ONE of:

Healthy
Stable
Moderate Risk
High Risk

Base the classification only on the supplied metrics.
Do not overstate risk when Default Rate is below 5%.

------------------------------------------------

## 2. Main Risk Drivers

Identify the key risks supported by the metrics.

Possible risks include:

• Credit Risk
• Concentration Risk
• Collection Risk
• Macroeconomic Risk

If Portfolio Profit comfortably exceeds Expected Loss,
explicitly mention that profitability adequately absorbs expected losses.

------------------------------------------------

## 3. Key Strengths

Identify the strongest portfolio characteristics.

Examples include:

• Strong profitability
• Healthy credit quality
• Low Expected Loss
• Strong collection efficiency
• Low Default Rate
• Diversified portfolio

Explain why each is a strength.

------------------------------------------------

## 4. Executive Recommendations

Recommendations must be fully data-driven.

Decision Rules

• If Default Rate <4% and NPA <6%
  - Maintain underwriting standards
  - Continue portfolio monitoring
  - Expand lending in profitable low-risk segments
  - Continue stress testing

• If Default Rate >6%
  - Tighten underwriting
  - Strengthen collections
  - Reduce exposure to risky borrowers

• If Portfolio Profit is significantly higher than Expected Loss
  - Recommend controlled portfolio growth.

• If Collection Efficiency <50%
  - Recommend improving collections.
Otherwise state that collections remain satisfactory.

------------------------------------------------

Rules

• Use only the supplied metrics.
• Never invent numbers.
• Justify every recommendation using the portfolio metrics.
• Write like a CRO presenting to the Board Risk Committee.
• Keep the report below 200 words.
"""
    response = call_llm(prompt)
    if response["success"]:
        st.write(response["text"])
    else:
        st.error(response["text"])

st.markdown("---")
st.subheader("Current Macroeconomic Environment")

cols = st.columns(4)
for i, (_, row) in enumerate(macro_df.iterrows()):
    cols[i].metric(
        row["Indicator"],
        f"{float(row['Value']):.1f} {row['Unit']}"
    )
st.caption(
    f"Data Source: RBI / World Bank | Last Updated: {macro_df['LastUpdated'][0]}"
)
st.markdown("---")

# PORTFOLIO HEALTH SCORE
# Formula: 100 - (DefaultRate*3) - (EL_Ratio*40) + (nim*0.5)

portfolio_health_score = round(
    100
    - (default_rate * 2)
    - (npa_rate * 3) 
    - (el_ratio * 25)
    + (nim * 0.2),
    1
)

portfolio_health_score = max(0, min(100, portfolio_health_score))

health_label = (
    "EXCELLENT" if portfolio_health_score >= 90 else
    "VERY GOOD"      if portfolio_health_score >= 80 else
    "GOOD"  if portfolio_health_score >= 70 else
    "MODERATE"      if portfolio_health_score >= 60 else
    "WEAK" if portfolio_health_score >= 50 else
    "HIGH RISK"
)

health_color = {
    "EXCELLENT": "#00C853",   # Bright Green
    "VERY GOOD": "#4CAF50",   # Green
    "GOOD": "#8BC34A",        # Light Green
    "MODERATE": "#FFC107",    # Amber
    "WEAK": "#FF9800",        # Orange
    "HIGH RISK": "#F44336"    # Red
}[health_label]

# SEGMENT TABLES  —  all on approved loans

#segmenting by customers
segment_table = (
    approved_df.groupby('CustomerSegment')
    .agg(Count=('LoanID','count'), Default_Rate=('DefaultFlag','mean'),
         Avg_PD=('PD','mean'), Avg_LGD=('LGD','mean'),
         Avg_RiskScore=('RiskScore','mean'), Total_EL=('EL','sum'))
    .round(4).reset_index()
    .sort_values('Default_Rate', ascending=False)
)

#segmenting by product
product_table = (
    approved_df.groupby('ProductType')
    .agg(Count=('LoanID','count'), Default_Rate=('DefaultFlag','mean'),
         Avg_PD=('PD','mean'), Avg_LGD=('LGD','mean'), Total_EL=('EL','sum'))
    .round(4).reset_index()
    .sort_values('Default_Rate', ascending=False)
)

#segmenting by region
region_table = (
    approved_df.groupby('Region')
    .agg(Count=('LoanID','count'), Default_Rate=('DefaultFlag','mean'),
         Avg_PD=('PD','mean'), Avg_LGD=('LGD','mean'), Total_EL=('EL','sum'))
    .round(4).reset_index()
    .sort_values('Default_Rate', ascending=False)
)

# cross segement
# "Which exact customer-product-region combinations are causing the most problems?"
cross_segment = (
    approved_df
    .groupby(
        ['CustomerSegment', 'ProductType', 'Region']
    )
    .agg(
        Count=('LoanID', 'count'),
        Default_Rate=('DefaultFlag', 'mean'),
        Avg_PD=('PD', 'mean'),
        Total_EL=('EL', 'sum')
    )
    .round(4)
    .reset_index()
)

cross_segment["GrowthScore"] = (
      cross_segment["Default_Rate"] * 0.50
    + cross_segment["Avg_PD"] * 0.25
    + (cross_segment["Total_EL"] / cross_segment["Total_EL"].max()) * 0.25
)

worst_segments = (
    cross_segment
    .sort_values(
        "Default_Rate",
        ascending=False
    )
    .head(10)
)

# TOP 5 BEST SEGMENTS
# Best = lowest default rate with at least 100 loans
# Why ? --> (to avoid tiny segments looking artificially good)
best_segments = (
    cross_segment[
        (cross_segment["Count"] >= 100) &
        (cross_segment["Default_Rate"] < approved_df["DefaultFlag"].mean())
    ]
    .sort_values("GrowthScore")
    .head(5)
)
best_segments.index += 1

# product concentration
product_concentration = (
    approved_df.groupby('ProductType')['LoanAmount'].sum()
    / approved_df['LoanAmount'].sum() * 100
).round(2).reset_index()
product_concentration.columns = ['ProductType', 'Exposure_%']

product_el_share = (
    approved_df.groupby("ProductType")["EL"]
    .sum()
    /
    approved_df["EL"].sum()
    *100
)

# region concentration
region_concentration = (
    approved_df.groupby('Region')['LoanAmount'].sum()
    / approved_df['LoanAmount'].sum() * 100
).round(2).reset_index()
region_concentration.columns = ['Region', 'Exposure_%']

# vintage trend
vintage_trend = (
    approved_df.groupby('Year')
    .agg(Default_Rate=('DefaultFlag','mean'), Count=('LoanID','count'),
         Total_EL=('EL','sum'))
    .round(4).reset_index()
)

# SCENARIO ENGINE
# To Predict portfolio behavior under stress.
scenario_df = approved_df.copy()        

if subprime_cutoff < 100:
    reject_mask = (
        (scenario_df['CustomerSegment'] == 'Subprime')
        & (scenario_df['RiskScore'] > subprime_cutoff)
    )
    scenario_df.loc[reject_mask, 'LoanApproved'] = 0

# MACRONOMIC STRESS
# recovery is not included as it does not create defaults.

macro_stress_index = (
    -0.30 * (gdp_change / current_gdp)
    +0.25 * (repo_change / current_repo)
    +0.20 * (inflation_change / current_inflation)
    +0.25 * (unemployment_change / current_unemployment)
    -0.10 * (credit_approval_strictness - 1)
)
macro_stress_index = np.clip(macro_stress_index, -0.50, 0.50)

# -----------------------------
# If NO stress -> identical portfolio
# -----------------------------
if abs(macro_stress_index) < 1e-8 \
   and recovery_stress == 1.0 \
   and credit_approval_strictness == 1.0 \
   and collection_boost == 1.0 \
   and subprime_cutoff == 100:

    scenario_df["Scenario_PD"] = scenario_df["PD"]
    scenario_df["Scenario_DefaultFlag"] = scenario_df["DefaultFlag"]
    scenario_df["Scenario_DPD"] = scenario_df["DPD"]
    scenario_df["Scenario_NPAFlag"] = scenario_df["NPAFlag"]
    scenario_df["Scenario_InterestEarned"] = scenario_df["InterestEarned"]
    scenario_df["Scenario_EL"] = scenario_df["EL"]
    scenario_df["Scenario_RecoveryAmount"] = scenario_df["RecoveryAmount"]
    scenario_df["Scenario_Profit"] = scenario_df["NetProfit"]
    scenario_df["Scenario_ExpectedLoss"] = scenario_df["EL"]

else:
    # PD
    scenario_df["Scenario_PD"] = (
        scenario_df["PD"] * (1 + macro_stress_index)
    ).clip(0, 1)

    #  DPD
    scenario_df["Scenario_DPD"] = (
        scenario_df["DPD"] * (1 + macro_stress_index)
    ).clip(0, 180)

    # Defaults
    scenario_df["Scenario_DefaultFlag"] = np.where(
        scenario_df["Scenario_DPD"] >= 120,
        1,
        0
    )
    
    # NPA Flag
    scenario_df["Scenario_NPAFlag"] = np.where(
        scenario_df["Scenario_DPD"] >= 90,
        1,
        0
    )

    # Interest
    approval_factor = 1 - 0.20 * (credit_approval_strictness - 1)
    scenario_df["Scenario_InterestEarned"] = (
        scenario_df["InterestEarned"]
        * (1 - 0.10 * macro_stress_index)
        * approval_factor
    )

    # Expected Loss
    scenario_df["Scenario_EL"] = (
        scenario_df["Scenario_PD"]
        * scenario_df["LGD"]
        * scenario_df["LoanAmount"]
    )

    # Recovery
    scenario_df["RecoveryRatio"] = np.where(
        scenario_df["EL"] > 0,
        scenario_df["RecoveryAmount"] / scenario_df["EL"],
        0.55
    )

    scenario_df["Scenario_RecoveryAmount"] = np.where(
        scenario_df["Scenario_DefaultFlag"] == 1,
        scenario_df["Scenario_EL"]
        * scenario_df["RecoveryRatio"]
        * recovery_stress
        * collection_boost
        * (1 - 0.20 * macro_stress_index),
        0
    )

    # Profit
    scenario_df["Scenario_Profit"] = (
        scenario_df["Scenario_InterestEarned"]
        - scenario_df["Scenario_EL"]
        + scenario_df["Scenario_RecoveryAmount"]
    )

    scenario_df['Scenario_ExpectedLoss'] = scenario_df["Scenario_EL"]

    scenario_total_el = scenario_df["Scenario_EL"].sum()

    scenario_nim = (
        (
            scenario_df["Scenario_InterestEarned"].sum()
            - scenario_total_el
        )
        / scenario_df["LoanAmount"].sum()
        * 100
    )

    scenario_el_ratio = (
        scenario_total_el
        / scenario_df["LoanAmount"].sum()
    )

    scenario_default_rate = round(scenario_df['Scenario_DefaultFlag'].mean() * 100, 2)

# debounced CSV save
output_path = Path(__file__).parent / "scenario_dataset.csv"
if scenario_key != st.session_state.get('last_saved_key'):
    scenario_df.to_csv(output_path, index=False)
    st.session_state['last_saved_key'] = scenario_key

scenario_default_rate = round(scenario_df['Scenario_DefaultFlag'].mean() * 100, 2)
scenario_npa_rate     = round(scenario_df['Scenario_NPAFlag'].mean() * 100, 2)
scenario_profit       = round(scenario_df['Scenario_Profit'].sum(), 2)
scenario_el           = round(scenario_df['Scenario_EL'].sum(), 2)

# ==============================
# LLM WHAT-IF SCENARIO SUMMARY
# ==============================
scenario_summary = pd.DataFrame({
    "Metric": [
        "Default Rate (%)",
        "Expected Loss",
        "Recovery Amount",
        "Interest Earned",
        "Profit"
    ],
    "Baseline": [
        default_rate,
        approved_df['EL'].sum(),
        approved_df['RecoveryAmount'].sum(),
        approved_df['InterestEarned'].sum(),
        approved_df['NetProfit'].sum()
    ],
    "Scenario": [
        scenario_default_rate,
        scenario_df['Scenario_EL'].sum(),
        scenario_df['Scenario_RecoveryAmount'].sum(),
        scenario_df['Scenario_InterestEarned'].sum(),
        scenario_profit
    ]
})

scenario_summary["Change"] = (scenario_summary["Scenario"]-scenario_summary["Baseline"])

# KPI DISPLAY — BASELINE (approved loans)
st.subheader("Baseline Portfolio KPIs (Approved Loans)")

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Default Rate",    f"{default_rate}%")
c2.metric("NPA Rate",        f"{npa_rate}%")
# c3.metric("Approval Rate",   f"{approval_rate}%")
c3.metric("Avg Risk Score",  avg_risk_score)
c4.metric("Expected Loss",   money_m(total_el))
c5.metric("Collection Eff.", f"{avg_collection_eff}%")

# ===============================
# PORTFOLIO HEALTH SCORE
# ===============================

st.subheader("Portfolio Health Score")

col_h1, col_h2, col_h3 = st.columns([1, 2, 2])

# ----------------------------
# Helper Function
# ----------------------------
def color_value(val):
    if val >= 0:
        return f"<span style='color:#00C853;font-weight:bold;'>+{val:.2f}</span>"
    return f"<span style='color:#F44336;font-weight:bold;'>{val:.2f}</span>"

el_ratio_percent = el_ratio * 100

# ----------------------------
# LEFT PANEL
# ----------------------------
with col_h1:

    st.metric(
        "Health Score",
        f"{portfolio_health_score:.1f} / 100"
    )

    st.markdown(
        f"""
        <div style="
        display:inline-block;
        padding:8px 18px;
        border-radius:18px;
        background:{health_color};
        color:white;
        font-weight:bold;
        font-size:16px;
        text-align:center;">
        {health_label}
        </div>
        """,
        unsafe_allow_html=True
    )

# ----------------------------
# GAUGE
# ----------------------------
with col_h2:

    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=portfolio_health_score,
        number={"font":{"size":34}},
        gauge={
            "axis":{"range":[0,100]},

            "bar":{"color":health_color},

            "steps":[
                {"range":[0,50],"color":"#BB0808"},      # High Risk
                {"range":[50,60],"color":"#FF9800"},     # Weak
                {"range":[60,70],"color":"#FFC107"},     # Moderate
                {"range":[70,80],"color":"#8BC34A"},     # Good
                {"range":[80,90],"color":"#4CAF50"},     # Very Good
                {"range":[90,100],"color":"#00C853"}     # Excellent
            ],

            "threshold":{
                "line":{"color":"black","width":4},
                "value":portfolio_health_score
            }
        }
    ))

    fig_gauge.update_layout(height=230,margin=dict(t=25,b=5,l=10,r=10))
    st.plotly_chart(fig_gauge,use_container_width=True)

# ----------------------------
# FORMULA
# ----------------------------
with col_h3:

    st.markdown(f"""
### Health Score Formula
`Health = 100 − (Default Rate × 2) − (NPA Rate × 3) − (EL Ratio × 25) + (NIM × 0.2)`

| Component | Value | Contribution |
|:---|---:|---:|
| Default Rate | {default_rate:.2f}% | {color_value(-(default_rate*2))} |
| NPA Rate | {npa_rate:.2f}% | {color_value(-(npa_rate*3))} |
| EL Ratio | {el_ratio:.2f} | {color_value(-(el_ratio*25))} |
| NIM | {nim:.2f}% | {color_value(nim*0.2)} |
| **Final Score** | | **{portfolio_health_score:.1f}/100** |

""", unsafe_allow_html=True)

    # ------------------------
    # Interpretation
    # ------------------------
    if portfolio_health_score >= 90:
        summary = "Portfolio quality is **excellent** with very low credit risk and strong profitability."

    elif portfolio_health_score >= 80:
        summary = "Portfolio quality is **very good** with healthy profitability and manageable credit risk."

    elif portfolio_health_score >= 70:
        summary = "Portfolio quality is **good**. Overall risk is under control, though continuous monitoring is recommended."

    elif portfolio_health_score >= 60:
        summary = "Portfolio quality is **moderate**. Certain customer segments require closer monitoring."

    elif portfolio_health_score >= 50:
        summary = "Portfolio quality is **weak**. Risk mitigation measures should be considered."

    else:
        summary = "Portfolio is under **high credit risk** and requires immediate management intervention."

    st.info(summary)

# SCENARIO KPIs
st.subheader("Scenario Stress Results")

c1, c2, c3, c4 = st.columns(4)

# -----------------------------
# Scenario Default
# -----------------------------
default_delta = scenario_default_rate - default_rate
with c1:
    st.metric(
        "Scenario Default",
        f"{scenario_default_rate:.2f}%"
    )
    st.markdown(
        delta_display(
            default_delta,
            is_good_when_increase=False,
            is_percent=True
        ),
        unsafe_allow_html=True
    )

# -----------------------------
# Scenario NPA
# -----------------------------
npa_delta = scenario_npa_rate - npa_rate
with c2:
    st.metric(
        "Scenario NPA",
        f"{scenario_npa_rate:.2f}%"
    )
    st.markdown(
        delta_display(
            npa_delta,
            is_good_when_increase=False,
            is_percent=True
        ),
        unsafe_allow_html=True
    )

# -----------------------------
# Scenario Profit
# -----------------------------
profit_delta = scenario_profit - total_profit
with c3:
    st.metric(
        "Scenario Profit",
        money_m(scenario_profit)
    )
    st.markdown(
        delta_display(
            profit_delta,
            is_good_when_increase=True,
            is_percent=False
        ),
        unsafe_allow_html=True
    )

# -----------------------------
# Scenario Expected Loss
# -----------------------------
el_delta = scenario_el - total_el
with c4:
    st.metric(
        "Scenario EL",
        money_m(scenario_el)
    )
    st.markdown(
        delta_display(
            el_delta,
            is_good_when_increase=False,
            is_percent=False
        ),
        unsafe_allow_html=True
    )


# SCENARIO CHARTS
col_l, col_r = st.columns(2)

# Scenario Default Rate by Product during stress
with col_l:
    product_default = (
        scenario_df.groupby('ProductType')['Scenario_DefaultFlag']
        .mean().mul(100).reset_index()
    )
    fig1 = px.bar(product_default, x='ProductType', y='Scenario_DefaultFlag',
                  color='Scenario_DefaultFlag', color_continuous_scale='Reds',
                  title="Scenario Default Rate by Product",
                  labels={'Scenario_DefaultFlag': 'Default Rate (%)'})
    st.plotly_chart(fig1, use_container_width=True)

# Scenario Default Rate by Region during stress 
with col_r:
    region_default = (
        scenario_df.groupby('Region')['Scenario_DefaultFlag']
        .mean().mul(100).reset_index()
    )
    fig2 = px.bar(region_default, x='Region', y='Scenario_DefaultFlag',
                  color='Scenario_DefaultFlag', color_continuous_scale='Reds',
                  title="Scenario Default Rate by Region",
                  labels={'Scenario_DefaultFlag': 'Default Rate (%)'})
    st.plotly_chart(fig2, use_container_width=True)

# Scenario Segment Ranking
scenario_segment_table = (
    scenario_df.groupby('CustomerSegment')
    .agg(Scenario_Default_Rate=('Scenario_DefaultFlag','mean'),
         Scenario_Avg_PD=('Scenario_PD','mean'),
         Scenario_Total_EL=('Scenario_EL','sum'))
    .round(4).reset_index()
    .sort_values('Scenario_Default_Rate', ascending=False)
)
scenario_segment_table['Rank'] = range(1, len(scenario_segment_table)+1)
st.subheader("Scenario Segment Ranking")
st.dataframe(scenario_segment_table, use_container_width=True)

# Vintage Default Trend
st.subheader("Vintage Default Trend")
fig_vintage = px.line(vintage_trend, x='Year', y='Default_Rate', markers=True,
                      title="Default Rate by Origination Year",
                      labels={'Default_Rate': 'Default Rate'})
fig_vintage.update_traces(line_color='#D62728', marker_size=8)
st.plotly_chart(fig_vintage, use_container_width=True)

# CONCENTRATION RISK 
st.subheader("Portfolio Concentration Risk")
col_l, col_r = st.columns(2)

# Shows:Exposure % across products.
with col_l:
    st.plotly_chart(px.pie(product_concentration, names='ProductType',
        values='Exposure_%', title="Loan Exposure by Product (%)"),
        use_container_width=True)
    
# Region Concentration Pie Shows:Loan exposure by geography
with col_r:
    st.plotly_chart(px.pie(region_concentration, names='Region',
        values='Exposure_%', title="Loan Exposure by Region (%)"),
        use_container_width=True)

# CROSS SEGMENT + TOP 5 BEST + TOP 10 RISKIEST
# Which exact combination causes maximum and minimum risk?
st.markdown("---")
st.subheader("Cross Segment Analysis")
tab_worst, tab_best = st.tabs(
    [
        " Top 10 Riskiest Segments",
        " Top 5 Best Segments"
    ]
)

# Worst Segments -- sorted by Default Rate
with tab_worst:
    st.caption(
        "Highest risk combinations based on default rate, "
        "expected loss and portfolio exposure."
    )
    with st.expander("Top 10 Riskiest Segment Combinations"):
        worst_display = worst_segments.copy()
        # Format large financial values
        for col in ['Total_EL', 'LoanAmount', 'TotalExposure']:
            if col in worst_display.columns:
                worst_display[col] = worst_display[col].apply(
                    lambda x: f"Rs. {x/1e6:.2f} M"
                )

        if 'Default_Rate' in worst_display.columns:
            worst_display['Default_Rate'] = (
                worst_display['Default_Rate'] * 100
            ).round(2).astype(str) + "%"

        if 'NPA_Rate' in worst_display.columns:
            worst_display['NPA_Rate'] = (
                worst_display['NPA_Rate'] * 100
            ).round(2).astype(str) + "%"
    
        st.dataframe(worst_display,use_container_width=True)

# Best Segments --  sorted by growth score
with tab_best:
    st.caption(
        "Best-performing segment combinations "
        "(low default risk and stable profitability). "
        "Potential targets for portfolio expansion."
    )

    with st.expander("Top 5 Best Segment Combinations"):
        best_display = best_segments.head(5).copy()
        for col in ['Total_EL', 'LoanAmount', 'TotalExposure']:
            if col in best_display.columns:
                best_display[col] = best_display[col].apply(
                    lambda x: f"Rs. {x/1e6:.2f} M"
                )

        if 'Default_Rate' in best_display.columns:
            best_display['Default_Rate'] = (
                best_display['Default_Rate'] * 100
            ).round(2).astype(str) + "%"

        if 'NPA_Rate' in best_display.columns:
            best_display['NPA_Rate'] = (
                best_display['NPA_Rate'] * 100
            ).round(2).astype(str) + "%"

        st.dataframe(best_display,use_container_width=True)

# Top 10 riskiest individual loans -- sorted by EL
st.markdown("---")
with st.expander("Click to View Top 10 Riskiest Loans"):
    st.caption(
    "Loans ranked by Expected Loss (EL). Higher EL indicates greater potential financial loss to the bank."
    )
    st.subheader("Top 10 Riskiest Loans")
    top10 = approved_df.sort_values('EL',ascending=False).head(10)  
    safe_cols = [
        c for c in
        ['LoanID','CustomerSegment','ProductType','Region','RiskScore','PD','LGD','LoanAmount','EL']
        if c in top10.columns
    ]
    display_df = top10[safe_cols].copy()
    display_df.index = range(1, len(display_df)+1)

    display_df["RiskScore"] = display_df["RiskScore"].round(2)
    display_df["PD"] = (display_df["PD"]*100).round(2).astype(str)+"%"
    display_df["LGD"] = (display_df["LGD"]*100).round(2).astype(str)+"%"

    # optional formatting for readability
    if 'LoanAmount' in display_df.columns:
        display_df['LoanAmount'] = (
            display_df['LoanAmount']
            .apply(lambda x: f"Rs. {x/1e6:.2f} M")
        )
    if 'EL' in display_df.columns:
        display_df['EL'] = (
            display_df['EL']
            .apply(lambda x: f"Rs. {x/1e6:.2f} M")
        )

    st.dataframe(display_df,use_container_width=True)


# WATERFALL PROFIT BRIDGE
# Shows:Baseline Profit -> Interest Impact -> Expected Loss Impact -> Recovery Impact -> Scenario Profit
# Purpose: Understand profit movement

st.subheader("Profit Waterfall")
interest_delta = round((scenario_df['Scenario_InterestEarned'].sum()
                         - approved_df['InterestEarned'].sum()) / 1e6, 2)
loss_delta     = round((scenario_df['Scenario_EL'].sum()
                         - approved_df['EL'].sum()) / 1e6, 2)
recovery_delta = round((scenario_df['Scenario_RecoveryAmount'].sum()
                         - approved_df['RecoveryAmount'].sum()) / 1e6, 2)

fig_wf = go.Figure(go.Waterfall(
    measure=["absolute","relative","relative","relative","total"],
    x=["Baseline Profit","Interest Delta","Loss Delta","Recovery Delta","Scenario Profit"],
    y=[round(total_profit/1e6,2), interest_delta, -loss_delta,
       recovery_delta, round(scenario_profit/1e6,2)],
    connector={"line": {"color": "rgb(63,63,63)"}},
    increasing={"marker": {"color": "#2CA02C"}},
    decreasing={"marker": {"color": "#D62728"}},
    totals={"marker": {"color": "#1F77B4"}}
))
fig_wf.update_layout(title="Profit Impact Bridge (Rs. Millions)",yaxis_title="Rs. Millions")
st.plotly_chart(fig_wf, use_container_width=True)

# ==============================
# LLM SCENARIO EXPLANATION
# ==============================
current_recovery = money_m(scenario_df["RecoveryAmount"].sum())
scenario_recovery = money_m(scenario_df["Scenario_RecoveryAmount"].sum())

def change_text(name, value):
    if abs(value) < 1e-6:
        return f"{name}: No change (0.00%)"
    elif value > 0:
        return f"{name}: Increased by {value:.2f}%"
    else:
        return f"{name}: Decreased by {abs(value):.2f}%"

gdp_text = change_text("GDP Growth", gdp_change)
repo_text = change_text("Repo Rate", repo_change)
inflation_text = change_text("Inflation", inflation_change)
unemployment_text = change_text("Unemployment", unemployment_change)

st.subheader("AI Scenario Interpretation")
if st.button("Explain This Scenario"):
    top_segments = (
        scenario_df
        .groupby("CustomerSegment")
        ["Scenario_DefaultFlag"]
        .mean()
        .sort_values(ascending=False)
        .head(5)
    )
    segment_text = "\n".join([
        f"{idx}: {round(val*100,2)}% Scenario Default Rate"
        for idx, val in top_segments.items()
    ])
    scenario_text = scenario_summary.to_string(index=False)
    prompt = f"""
You are the Chief Risk Officer interpreting a banking stress-test scenario.
Scenario Severity
-----------------
{severity}
Macroeconomic Changes
---------------------
GDP Growth
{gdp_text}
Repo Rate
{repo_text}
Inflation
{inflation_text}
Unemployment
{unemployment_text}
----------------
Portfolio Impact
----------------
Default Rate
{default_rate}% → {scenario_default_rate}%
NPA Rate
{npa_rate}% → {scenario_npa_rate}%
Expected Loss
{money_m(total_el)} → {money_m(scenario_el)}
Recovery Amount
{current_recovery} → {scenario_recovery}
Portfolio Profit
{money_m(total_profit)} → {money_m(scenario_profit)}
------------------------------------------------
Most Affected Customer Segments
{segment_text}
------------------------------------------------
Scenario Metrics
{scenario_text}
------------------------------------------------
Instructions
Interpret the scenario using ONLY the supplied data.
For every macroeconomic variable:
• State whether it Increased, Decreased or remained Unchanged.
• Explain how that change would normally affect portfolio risk.
• Confirm whether the portfolio metrics support that relationship.
• Do not claim an improvement or deterioration unless supported by the observed metrics.
------------------------------------------------
Provide EXACTLY these sections:
## 1. Scenario Summary
Summarise the overall stress scenario.
------------------------------------------------
## 2. Portfolio Impact
Explain changes in:
• Default Rate
• NPA Rate
• Expected Loss
• Recovery
• Profit
Clearly explain why each metric increased, decreased or remained stable.
------------------------------------------------
## 3. Most Affected Customer Segments
Identify the customer segments most affected and explain why using the supplied default rates.
------------------------------------------------
## 4. Recommended Banking Actions
Recommendations must be data-driven.
Examples:
• Tighten underwriting when Default Rate increases.
• Strengthen collections when NPA increases.
• Improve recovery when Expected Loss rises.
• Expand lending cautiously only when portfolio risk improves.
------------------------------------------------
Rules
• Use only the supplied metrics.
• Never invent numbers.
• Do not contradict the observed portfolio results.
• Write in executive banking language suitable for a Board Risk Committee.
• Keep the response below 200 words.
"""
    result = call_llm(prompt)
    if result["success"]:
        st.write(result["text"])
    else:
        st.error(result["text"])

# FEATURE PERFORMANCE ANALYSIS
st.markdown("---")
st.header("Feature Performance Analysis")
st.caption(
    f"Analysis on {len(approved_df):,} approved loans. "
    "Segments pre-computed by EDA.py. "
    "Click 'Generate Insights' for LLM analysis."
)
if segments_df is None:
    st.error(
        "feature_segments.csv not found. "
        "Run:  python EDA.py  then restart the app."
    )
    st.stop()

# FEATURE RANKING TABLE
# FinalScore = 0.4*RF_Rank + 0.4*XGB_Rank + 0.2*MI_Rank

st.subheader("Feature Ranking Table")
if importance_df is not None:
    with st.expander("View ML Feature Importance Ranking"):
        # Show only FINAL_FEATURES rows in FinalRank order
        rank_display = (
            importance_df[
                importance_df['Feature'].isin(FINAL_FEATURES)
            ]
            .sort_values('FinalScore')
            .reset_index(drop=True)
        )
        rank_display.index = rank_display.index + 1

        # Select columns
        rank_cols = [
            'Feature',
            'RF_Rank',
            'XGB_Rank',
            'MI_Rank',
            'FinalScore',
            'FinalRank',
            'RF_Importance',
            'XGB_Importance',
            'MI_Score'
        ]
        rank_cols = [
            c for c in rank_cols 
            if c in rank_display.columns
        ]
        st.dataframe(
            rank_display[rank_cols],
            use_container_width=True
        )
        # -----------------------------
        # Feature Importance Chart
        # -----------------------------
        chart_df = (
            rank_display
            .sort_values(
                "FinalScore",
                ascending=False
            )
            .head(16)
        )
        fig_imp = px.bar(
            chart_df,
            x="FinalScore",
            y="Feature",
            orientation="h",
            title="ML Identified Critical Features",
            labels={
                "FinalScore":
                "Combined Rank Score"
            }
        )
        fig_imp.update_layout(
            yaxis_title=""
        )
        st.plotly_chart(
            fig_imp,
            use_container_width=True
        )
else:
    st.warning("feature_importance.csv not found. Run EDA.py.")

# SESSION STATE INIT
if 'feature_insights'       not in st.session_state:
    st.session_state.feature_insights = {}
if 'agg_recommendations'    not in st.session_state:
    st.session_state.agg_recommendations = None
if 'feature_insights_ready' not in st.session_state:
    st.session_state.feature_insights_ready = False

# GENERATE ALL FEATURE INSIGHTS BUTTON
# Loops through all 15 features, one Groq call per feature,
# 2s sleep between calls (respects 30 req/min free tier).
# Responses cached in session_state — won't re-call on rerun.

DEMO_FEATURES = FINAL_FEATURES[:10] # In demo --- show 10 top risk driving features

st.markdown("---")
if st.button("Generate Insights", type="primary"):

    approved_total = len(approved_df)
    overall_dr     = default_rate
    overall_npa    = npa_rate
    progress_bar   = st.progress(0, text="Starting...")
    status_text    = st.empty()
    worst_segments = []

    for idx, feature in enumerate(DEMO_FEATURES):
        status_text.text(
            f"Generating insight {idx+1}/{len(DEMO_FEATURES)}: {feature}"
        )
        progress_bar.progress(
            idx / len(DEMO_FEATURES),
            text=f"Processing {feature}..."
        )

        feat_df = segments_df[segments_df['Feature'] == feature].copy()

        if feat_df.empty:
            st.warning(f"No segment data for {feature} — skipping.")
            continue

        # worst segment for aggregate prompt
        worst_row = feat_df.sort_values(
                ["Default_Rate", "NPA_Rate", "Avg_PD"],
                ascending=[False, False, False]
        ).iloc[0]
        worst_segments.append({
            'FinalRank':     FINAL_FEATURES.index(feature) + 1,
            'Feature':       feature,
            'Worst_Segment': worst_row['Segment'],
            'Default_Rate':  worst_row['Default_Rate'],
            'Total_EL':      money_m(worst_row['Total_EL']),
            'Count':         worst_row['Count'],
            'LoanShare':     worst_row['LoanShare'],
            'Avg_Profit':    money_m(worst_row['Avg_Profit']),
            # 'RiskRank':      worst_row['RiskRank']
        })
        display_feat_df = feat_df.copy()
        display_feat_df = display_feat_df.sort_values(
            "Default_Rate",
            ascending=False
        ).reset_index(drop=True)

        percent_cols = [
            "Default_Rate",
            "NPA_Rate",
            "Avg_PD",
            "Avg_LGD",
            "LoanShare"
        ]

        for col in percent_cols:
            if col in display_feat_df.columns:
                display_feat_df[col] = (
                    display_feat_df[col] * 100
                ).round(2).astype(str) + "%"
        
        display_feat_df["Total_EL"] = (
            display_feat_df["Total_EL"]
            .apply(money_m)
        )

        display_feat_df["Avg_Profit"] = (
            display_feat_df["Avg_Profit"]
            .apply(money_m)
        )

        display_feat_df["Default_vs_Portfolio"] = (
            display_feat_df["Default_vs_Portfolio"]
            .round(2)
        )

        display_feat_df["Profit_vs_Portfolio"] = (
            display_feat_df["Profit_vs_Portfolio"]
            .round(2)
        )

        display_feat_df["Count"] = (
            display_feat_df["Count"]
            .astype(int)
        )

        display_feat_df["RiskRank"] = (
            display_feat_df["RiskRank"]
            .astype(int)
        )
        feature_prompt = f"""
You are the Chief Risk Officer (CRO) of a leading Indian retail bank.
Analyze ONE portfolio feature and provide executive-level insights for senior management.
Portfolio Summary
-----------------
Approved Loans: {approved_total:,}
Overall Portfolio Default Rate: {overall_dr:.2f}%
Overall Portfolio NPA Rate: {overall_npa:.2f}%
Feature Analyzed:
{feature}
Feature Importance Rank:
#{DEMO_FEATURES.index(feature)+1} out of 15 most important portfolio drivers.

Segment Performance Table
-------------------------
{table_to_str(display_feat_df.drop(columns=["Feature"]))}

Important Banking Principles
• Credit Risk should be assessed using:
  - Default Rate
  - NPA Rate
  - Avg PD
  - Avg LGD
• Financial Exposure should be assessed using:
  - LoanShare
  - Total Expected Loss
• Expected Loss depends on:
  PD × LGD × Exposure

A high Expected Loss often reflects larger exposure rather than weaker credit quality.
Always distinguish Credit Risk from Financial Exposure.
Provide the analysis using EXACTLY the following structure.

## 1. Executive Summary
Summarize this feature.
Identify:
• Best-performing segment
• Worst-performing segment
Compare them using:
• Default Rate
• NPA Rate
• Avg PD

Explain why the best segment performs better.
State whether this feature is a major portfolio risk driver.
Mention at least two numerical values.
------------------------------------------------------------
## 2. Portfolio Comparison
Compare the highest-default segment with the overall portfolio.
Include:
• Default Rate vs Portfolio
• NPA Rate
• Loan Count
• LoanShare
• Total Expected Loss
• Average Profit
Classify exposure as:
Small (<10%)
Medium (10–25%)
Large (>25%)
Explain whether the portfolio impact comes mainly from credit risk or exposure.
------------------------------------------------------------
## 3. Business Impact
Separate the analysis into:
Credit Risk
(Default Rate, NPA Rate, Avg PD)
Financial Exposure
(LoanShare, Total Expected Loss)
Profitability
(Avg Profit)
Classify the segment as one of:
• High Risk / High Exposure
• High Risk / Low Exposure
• Low Risk / High Exposure
• Low Risk / Low Exposure
Conclude whether management should prioritise reducing credit risk or concentration risk.
------------------------------------------------------------
## 4. Root Cause
Explain why the segment exhibits poor credit quality.
Base your explanation only on:
• Default Rate
• NPA Rate
• Avg PD
• Avg LGD
Use banking reasoning.
Do not use LoanShare or Expected Loss as root causes.
------------------------------------------------------------
## 5. Recommended Actions
Provide 3–4 recommendations.
Use EXACTLY this format:
### Recommendation <number>
- **Recommended Action**
One concrete banking action.
- **Reason**
Justify using at least two portfolio metrics.
- **Expected Direction of Impact**
Choose ONE:
• Reduce Default Risk
• Reduce Expected Loss
• Improve Recovery
• Improve Portfolio Quality
• Improve Profitability
Reduce exposure ONLY when:
• Default Rate is above portfolio average
• NPA Rate is above portfolio average
• Expected Loss is materially high
Do not reduce exposure solely because Expected Loss is high.
------------------------------------------------------------
## 6. Priority Level
Choose ONE:
CRITICAL
HIGH
MEDIUM
LOW
Priority should primarily depend on:
• Default Rate
• NPA Rate
• Avg PD
LoanShare and Expected Loss should only increase priority when credit risk is already elevated.
------------------------------------------------------------
Rules
• Use only supplied numbers.
• Never invent statistics.
• Do not repeat the same metric unnecessarily.
• Show rates as percentages.
• Display monetary values in Million (M) or Billion (B).
• Write in executive banking language suitable for a Board Risk Committee.
• Keep the response below 250 words.
"""
        result = call_llm(feature_prompt)
        st.session_state.feature_insights[feature] = (
            result['text'] if result['success']
            else f"Error: {result['text']}"
        )
        time.sleep(2)   # respect 30 req/min free tier

    progress_bar.progress(1.0, text="All features done.")
    status_text.text("Generating recommendations...")

    # ----------------------------------------------------------
    # AGGREGATE RECOMMENDATIONS
    # ----------------------------------------------------------

    worst_df = pd.DataFrame(worst_segments)

    product_concentration = (
        approved_df
        .groupby("ProductType")
        .agg(
            Exposure=("LoanAmount","sum"),
            Loans=("LoanID","count"),
            Default_Rate=("DefaultFlag","mean")
        )
        .reset_index()
    )

    product_concentration["Exposure_Share"] = (
        product_concentration["Exposure"]
        /
        product_concentration["Exposure"].sum()
        *100
    )

    region_concentration = (
        approved_df
        .groupby("Region")
        .agg(
            Exposure=("LoanAmount","sum"),
            Loans=("LoanID","count"),
            Default_Rate=("DefaultFlag","mean")
        )
        .reset_index()
    )

    region_concentration["Exposure_Share"] = (
        region_concentration["Exposure"]
        /
        region_concentration["Exposure"].sum()
        *100
    )

    concentration_text = f"""

    PRODUCT CONCENTRATION:
    {product_concentration.to_string(index=False)}
    REGION CONCENTRATION:
    {region_concentration.to_string(index=False)}
    """
    
    agg_prompt = f"""
You are the Chief Risk Officer (CRO) of a leading Indian Retail Bank preparing a Board Risk Committee report.
=========================================================
PORTFOLIO SUMMARY
=========================================================
Approved Portfolio:
{approved_total:,} Loans
Overall Default Rate:
{overall_dr:.2f}%
Total Expected Loss:
{money_m(approved_df['EL'].sum())}
=========================================================
WORST SEGMENTS ACROSS IMPORTANT FEATURES
=========================================================
{table_to_str(worst_df)}
=========================================================
CONCENTRATION RISK DATA
=========================================================
{concentration_text}
Important Banking Principle
Separate:
• Credit Risk
• Financial Exposure
• Concentration Risk
High Expected Loss often reflects larger exposure rather than weaker credit quality.
=========================================================
TASK 1 — CONCENTRATION RISK ANALYSIS
=========================================================
## 1. Concentration Risk
Analyse concentration across Products and Regions.
For both Products and Regions identify:
• Highest Exposure Share
• Exposure Amount
• Default Rate
State whether concentration is acceptable.
Identify any area where:
• Exposure Share is high
AND
• Default Rate exceeds the portfolio average.
Explain the overall concentration risk.
=========================================================
TASK 2 — PRIORITISED BANK LEVEL RECOMMENDATIONS
=========================================================
Ignore features that have
• Low Expected Loss
• Low Exposure
• Default Rate close to portfolio average
DO NOT recommend features simply because they appear first.
Rank recommendations primarily using:
• Default Rate
• Avg PD
• NPA Rate
Use Expected Loss, Exposure and Feature Importance only as secondary ranking factors.
The recommendation with the greatest portfolio impact MUST appear first.
Recommendations MUST NOT contradict each other.
For each recommendation provide EXACTLY (in bullet points):
---------------------------------------------------------
Provide the TOP 6 recommendations.
Use EXACTLY this format:
### Recommendation #
Feature
Worst Segment
Priority
Current Default Rate
Current Expected Loss
Risk Explanation
Recommended Action
Reason
Expected Portfolio Benefit
(Choose ONE)
• Reduce Default Risk
• Reduce Expected Loss
• Improve Recovery
• Improve Portfolio Quality
• Improve Profitability
• Reduce Concentration Risk
Implementation Difficulty
---------------------------------------------------------
Rules
• Use only supplied data.
• Never invent statistics.
• Do not estimate improvements.
• Do not recommend conflicting actions.
• Display monetary values in Million (M) or Billion (B).
• Use executive banking language.

=========================================================
TASK 3 — EXECUTIVE CONCLUSION
=========================================================
## 3. Executive Conclusion
Include:
• Portfolio Health
(Healthy / Stable / Watchlist / Weak)
Justify using:
- Default Rate
- NPA Rate
- Expected Loss
• Largest Portfolio Risk
(Highest credit-risk feature)
• Strongest Portfolio Area
(Low Default, Low NPA, Good Profitability)
• Immediate Management Priority
• Long-Term Strategic Focus
• Overall Risk Classification
(Low / Medium / High / Critical)
Do not classify risk based solely on Expected Loss.
Important Banking Principle
Expected Loss = PD × LGD × Exposure.
A large Expected Loss often reflects larger exposure rather than poorer credit quality.
Prioritize improving credit quality before reducing exposure.
Recommendations should improve credit quality rather than simply reduce exposure.
Keep the complete response under 600 words.
"""
    agg_result = call_llm(agg_prompt)
    st.session_state.agg_recommendations = (
        agg_result['text'] if agg_result['success']
        else f"Error: {agg_result['text']}"
    )

    st.session_state.feature_insights_ready = True
    status_text.text("Done.")
    st.success(f"All {len(DEMO_FEATURES)} feature insights generated.")

# ============================================================
# DISPLAY — PER-FEATURE EXPANDERS
# ============================================================
if st.session_state.feature_insights_ready or st.session_state.feature_insights:

    st.subheader("Feature-Level Insights")

    for rank, feature in enumerate(DEMO_FEATURES, 1):

        feat_df = segments_df[segments_df['Feature'] == feature].copy()
        if feat_df.empty:
            continue

        insight_text = st.session_state.feature_insights.get(feature)

        with st.expander(f"#{rank}  {feature}", expanded=False):

            col_t, col_c = st.columns([1, 1])

            with col_t:
                st.markdown("**Segment Performance Table**")
                st.dataframe(
                    feat_df.drop(columns=['Feature']),
                    use_container_width=True
                )

            with col_c:
                fig_feat = px.bar(
                    feat_df, x='Segment', y='Default_Rate',
                    color='Default_Rate', color_continuous_scale='Reds',
                    title=f"Default Rate by {feature} Segment",
                    labels={'Default_Rate': 'Default Rate'}
                )
                fig_feat.update_layout(xaxis_tickangle=-30, showlegend=False)
                st.plotly_chart(fig_feat, use_container_width=True)

            if insight_text:
                st.markdown("**AI Insight**")
                st.markdown(insight_text)
            else:
                st.caption(
                    "Click 'Generate Insights' to get AI analysis."
                )

# ============================================================
# AGGREGATE RECOMMENDATIONS
# ============================================================

if st.session_state.agg_recommendations:
    st.subheader("Bank-Level Recommendations")
    st.markdown(st.session_state.agg_recommendations)
    # ==============================
    # COMPLETE REPORT DOWNLOAD
    # ==============================
    feature_text = "\n\n".join([
        f"{'='*60}\n"
        f"FEATURE #{DEMO_FEATURES.index(f)+1}: {f}\n"
        f"{'='*60}\n"
        f"{t}"
        for f, t in st.session_state.feature_insights.items()
    ])
    # Portfolio KPI section
    portfolio_text = f"""
PORTFOLIO OVERVIEW
Total Approved Loans:
{len(approved_df):,}
Default Rate:
{default_rate:.2f}%
NPA Rate:
{npa_rate:.2f}%
Expected Loss:
{approved_df['ExpectedLoss'].sum():,.2f}
Average Profit:
{approved_df['NetProfit'].mean():,.2f}
Portfolio Health Score:
{portfolio_health_score}
"""
    # Scenario section
    scenario_text = f"""
WHAT-IF STRESS ANALYSIS
Scenario Type:
{severity}
Baseline Default Rate:
{default_rate:.2f}%
Scenario Default Rate:
{scenario_default_rate:.2f}%
Default Rate Change:
{(scenario_default_rate-default_rate):.2f}%
Scenario Expected Loss:
{scenario_df['Scenario_ExpectedLoss'].sum():,.2f}
Scenario Profit:
{scenario_profit:,.2f}
"""
    # Vintage section
    vintage_text = ""
    if "vintage_insight" in st.session_state:
        vintage_text = st.session_state.vintage_insight

    full_report = (
        "AI BANKING PORTFOLIO RISK ANALYSIS REPORT\n"
        + "="*60
        + "\n\n"
        + "EXECUTIVE PORTFOLIO SUMMARY\n"
        + "="*60
        + "\n"
        + st.session_state.get(
            "portfolio_overview",
            "Not Generated"
        )
        + "\n\n"
        + portfolio_text
        + "\n\n"
        + "FEATURE LEVEL RISK INSIGHTS\n"
        + "="*60
        + "\n"
        + feature_text
        + "\n\n"
        + "STRESS TESTING ANALYSIS\n"
        + "="*60
        + "\n"
        + scenario_text
        + "\n\n"
        + "VINTAGE TREND ANALYSIS\n"
        + "="*60
        + "\n"
        + vintage_text
        + "\n\n"
        + "BANK LEVEL RECOMMENDATIONS\n"
        + "="*60
        + "\n"
        + st.session_state.agg_recommendations
    )

    st.download_button(
        label="Download Complete Portfolio Report",
        data=full_report,
        file_name="Credit_Risk_Portfolio_Report.txt",
        mime="text/plain"
    )

# ============================================================
# RAG ENGINE — EXPANDED TO ALL 15 FEATURE SEGMENTS
# ============================================================
if segments_df is not None:

    rag_df = segments_df.copy()

    def risk_alias(dr):
        if dr >= 0.10:   return "very high risk worst critical severe"
        elif dr >= 0.06: return "high risk elevated concerning"
        elif dr >= 0.03: return "moderate risk average"
        else:            return "low risk healthy safe best"

    feature_rank = {
        f:i+1
        for i,f in enumerate(DEMO_FEATURES)
    }

    rag_df["ImportanceRank"] = (
        rag_df["Feature"]
        .map(feature_rank)
        .fillna(99)
    )

    rag_df["RAG_Text"] = (
        "Feature: " + rag_df["Feature"].astype(str)
        + ", Segment: " + rag_df["Segment"].astype(str)
        + ", Count: " + rag_df["Count"].astype(str)
        + ", Loan Share: " + rag_df["LoanShare"].astype(str)
        + ", Default Rate: " + rag_df["Default_Rate"].astype(str)
        + ", NPA Rate: " + rag_df["NPA_Rate"].astype(str)
        + ", Avg PD: " + rag_df["Avg_PD"].astype(str)
        + ", Avg LGD: " + rag_df["Avg_LGD"].astype(str)
        + ", Total Expected Loss: " + rag_df["Total_EL"].astype(str)
        + ", Average Profit: " + rag_df["Avg_Profit"].astype(str)
        + ", Default vs Portfolio: " + rag_df["Default_vs_Portfolio"].astype(str)
        + ", Profit vs Portfolio: " + rag_df["Profit_vs_Portfolio"].astype(str)
        + ", Risk Rank: " + rag_df["RiskRank"].astype(str)
        + ", Performance: " + rag_df["PerformanceFlag"].astype(str)
        + ", Risk Level: " + rag_df["Default_Rate"].apply(risk_alias)
        +  ", Importance Rank: " + rag_df["ImportanceRank"].astype(str)
    )

    vectorizer   = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(rag_df['RAG_Text'])

    def retrieve_relevant_context(query, top_k=15):

        query_lower = query.lower()

        FEATURE_MAP = {
            "income": "AnnualIncome",
            "annual income": "AnnualIncome",
            "salary": "AnnualIncome",

            "credit score": "CreditScore",
            "score": "CreditScore",

            "region": "Region",
            "location": "Region",

            "product": "ProductType",
            "loan type": "ProductType",

            "loan amount": "LoanAmount",

            "payment": "PaymentHistory",

            "debt": "TotalDebtToIncomeRatio",

            "savings": "SavingsAccountBalance",

            "age":"Age",

            "employment":"EmploymentType",

            "occupation":"EmploymentType",

            "tenure":"LoanTenure",

            "emi":"EMI",

            "ltv":"LoanToValue",

            "loan to value":"LoanToValue",

            "credit utilization":"CreditUtilization",

            "utilization":"CreditUtilization",

            "prior default":"PreviousLoanDefaults",

            "default history":"PreviousLoanDefaults",

            "payment history":"PaymentHistory",

            "utility":"UtilityBillsPaymentHistory",

            "utility bills":"UtilityBillsPaymentHistory"
        }

        detected_feature = None

        for key,value in FEATURE_MAP.items():
            if key in query_lower:
                detected_feature = value
                break
        # -----------------------------
        # Direct Feature Retrieval
        # -----------------------------
        if detected_feature:
            feature_data = (
                rag_df[rag_df["Feature"] == detected_feature]
                .sort_values(
                    ["ImportanceRank","Default_Rate"],
                    ascending=[True,False]
                )
            )

            if len(feature_data) > 0:
                return "\n".join(
                    feature_data["RAG_Text"]
                )


        segment_match = (
            rag_df[
                rag_df["Segment"]
                .astype(str)
                .str.lower()
                .str.contains(query_lower)
            ]
            .sort_values(
                ["ImportanceRank","Default_Rate"],
                ascending=[True,False]
            )
        )

        if len(segment_match):
            return "\n".join(segment_match["RAG_Text"])
        
    # -----------------------------
    # TF-IDF fallback
    # -----------------------------

        query_vector = vectorizer.transform(
            [query]
        )
        scores = cosine_similarity(
            query_vector,
            tfidf_matrix
        )

        top_indices = (
            scores.argsort()[0][-top_k*2:][::-1]
        )
        retrieved = (
            rag_df.iloc[top_indices]
            .sort_values(
                ["ImportanceRank","Default_Rate"],
                ascending=[True,False]
            )
        )
        return "\n".join(retrieved.head(top_k)["RAG_Text"])
else:
    def retrieve_relevant_context(query, top_k=6):
        return "No segment data available. Run EDA.py first."

# ============================================================
# CHATBOT
# ============================================================
# Example of questions we can ask chatbot :- 
# Which customer segment has highest default rate?,
# Which product contributes maximum EL?
# What happens under severe economic stress?
# Which segment should we target for growth?
# What mitigation actions do you recommend?
# Which annual income segment should the bank target?

st.markdown("---")
st.subheader("AI Banking Intelligence Chatbot")
st.caption(
    "Ask questions about risk, profitability, segments, "
    "stress scenarios and recommendations."
)


if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

user_question = st.text_input("Ask portfolio questions")

if st.button("Ask AI"):
    question = user_question.lower()

    # ==========================
    # QUESTION INTENT DETECTION
    # ==========================   
    if any(word in question for word in [
        "target",
        "growth",
        "focus on",
        "expand",
        "best segment",
        "which customer"
    ]):
        intent = "GROWTH"
        intent_instruction = """
        Recommend growth ONLY if
        • Default Rate below portfolio average
        • Profit above portfolio average
        • Loan Share > 5%
        • Expected Loss below portfolio average
        Otherwise explain why no segment qualifies.
        """
    elif any(word in question for word in [
            "risk",
            "danger",
            "worst",
            "critical",
            "high default",
            "problem"
    ]):
        intent = "RISK"
        intent_instruction = """
        Prioritize risk using
        1 Expected Loss
        2 Portfolio Share
        3 Default Rate
        4 LGD
        Never rank solely by Default Rate.
        """
    elif any(word in question for word in [
            "cro",
            "chief risk",
            "bank strategy",
            "overall recommendation",
            "portfolio strategy"
    ]):
        intent = "CRO_STRATEGY"
        intent_instruction = """
    The user wants senior management recommendations.
    Provide bank-level strategic actions.
    Cover:
    1. Portfolio strategy
    2. Credit policy changes
    3. Risk monitoring framework
    4. Profitability improvement
    5. Growth opportunities
    Do NOT only mention risky segments.
    Think like a CRO presenting to the board.
    """
    elif any(x in question for x in [
        "overview",
        "summary",
        "portfolio",
        "health",
        "dashboard"
    ]):
        intent = "PORTFOLIO"
        intent_instruction = """
        Summarize the entire portfolio.
        Mention
        Portfolio Health
        Default Rate
        NPA
        Exposure
        Expected Loss
        Profitability
        Main Risks
        Growth Opportunities
    """
    elif any(x in question for x in [
        "why",
        "reason",
        "cause",
        "explain"
    ]):
        intent = "WHY"
        intent_instruction = """
            Explain the business reason.
            Support using portfolio numbers.
            Do not invent causes and numbers.
    """
    elif any(word in question for word in [
            "mitigation",
            "reduce risk",
            "control loss",
            "prevent default",
            "risk action",
            "what should we do for risky segments"
    ]):
        intent = "MITIGATION"
        intent_instruction = """
    The user wants risk mitigation actions.
    Focus on:
    1. Identify risky segments
    2. Explain why they are risky
    3. Give segment-specific actions
    Examples:
    - stricter underwriting
    - credit limits
    - monitoring
    - restructuring
    - pricing adjustment
    Do not give generic banking advice.
    """
    elif any(word in question for word in [
            "profit",
            "profitable",
            "increase revenue",
            "earning"
    ]):
        intent = "PROFIT"
        intent_instruction = """
        The user wants profitability analysis.
        Identify:
        - Most profitable segments
        - Profit drivers
        - Low risk high return opportunities
        Recommend growth strategy.
        """
    elif any(x in question for x in [
            "compare",
            "difference",
            "versus",
            "vs",
            "better than"
    ]):
        intent = "COMPARE"
        intent_instruction = """
            Whenever user asks Compare,
            always produce a comparison table
            Segment
            Default Rate
            NPA
            Expected Loss
            Profit
            Risk Level
            Recommendation
            Then conclude with which segment is preferable.
        """
    elif any(x in question for x in [
            "top",
            "highest",
            "lowest",
            "best",
            "worst",
            "rank"
    ]):
        intent = "TOP_RANKING"
        intent_instruction = """
        Return ranked list.
        Explain why.
        Mention exact numbers.
    """
    else:
        intent = "GENERAL"
        intent_instruction = """
        Answer using portfolio metrics.
        Identify important insights from available data.
        """
    # ====================================================
    # QUESTION TYPE DETECTION
    # ====================================================
    scenario_question = any(
        x in question
        for x in [
            "stress",
            "scenario",
            "shock",
            "gdp",
            "inflation",
            "repo",
            "unemployment",
            "what happens",
            "interest rate",
            "recession",
            "economic slowdown",
            "macro",
            "economy",
            "rate hike",
            "stress test"
        ]
    )


    target_question = any(
        x in question
        for x in [
            "target",
            "focus",
            "growth",
            "best segment",
            "which segment"
        ]
    )

    # ====================================================
    # FEATURE DETECTION
    # ====================================================
    FEATURE_MAP = {
            "income": "AnnualIncome",
            "annual income": "AnnualIncome",
            "salary": "AnnualIncome",

            "credit score": "CreditScore",
            "score": "CreditScore",

            "region": "Region",
            "location": "Region",

            "product": "ProductType",
            "loan type": "ProductType",

            "loan amount": "LoanAmount",

            "payment": "PaymentHistory",

            "debt": "TotalDebtToIncomeRatio",

            "savings": "SavingsAccountBalance",

            "age":"Age",

            "employment":"EmploymentType",

            "occupation":"EmploymentType",

            "tenure":"LoanTenure",

            "emi":"EMI",

            "ltv":"LoanToValue",

            "loan to value":"LoanToValue",

            "credit utilization":"CreditUtilization",

            "utilization":"CreditUtilization",

            "prior default":"PreviousLoanDefaults",

            "default history":"PreviousLoanDefaults",

            "payment history":"PaymentHistory",

            "utility":"UtilityBillsPaymentHistory",

            "utility bills":"UtilityBillsPaymentHistory"
        }

    detected_feature = None

    for key,value in FEATURE_MAP.items():
        if key in question:
            detected_feature=value
            break

    # ====================================================
    # CONTEXT GENERATION
    # ====================================================

    if scenario_question:
        rag_context = f"""

PORTFOLIO STRESS SCENARIO

Current Default Rate:
{default_rate}%
Scenario Default Rate:
{scenario_default_rate}%
Current NPA Rate:
{npa_rate}%
Scenario NPA Rate:
{scenario_npa_rate}%
Expected Loss:
{money_m(total_el)}
Portfolio Profit:
{money_m(total_profit)}
Average Profit per Loan:
{money_m(approved_df["NetProfit"].mean())}
Average Expected Loss:
{money_m(approved_df["EL"].mean())}
Analyze only stress impact.
Do not discuss unrelated customer segments.
"""


    else:
        retrieval_question = user_question
        if detected_feature:
            retrieval_question += f"""

Analyze {detected_feature} segments.

Compare:
- Default Rate
- NPA Rate
- Expected Loss
- Profitability
- Segment risk

"""
            
        if intent == "GENERAL":
            top_k = 8
        elif intent == "COMPARE":
            top_k = 12
        elif intent == "CRO_STRATEGY":
            top_k = 20
        else:
            top_k = 10

        rag_context = retrieve_relevant_context(
            retrieval_question,
            top_k=top_k
        )
    # ====================================================
    # CHAT HISTORY
    # ====================================================

    previous_context = ""

    for chat in st.session_state.chat_history[-3:]:
        previous_context += (
            f"\nUser: {chat['user']}"
            f"\nAssistant: {chat['assistant'][:400]}"
        )

    # ====================================================
    # LLM PROMPT
    # ====================================================

    chatbot_prompt=f"""

You are a Chief Risk Officer of a retail bank.
Use ONLY the provided portfolio data.
Never create imaginary segments.

Portfolio Summary
Approved Loans: {len(approved_df):,}
Exposure: {money_m(approved_df['LoanAmount'].sum())}
Default Rate: {default_rate:.2f}%
NPA Rate: {npa_rate:.2f}%
Expected Loss: {money_m(total_el)}
Profit: {money_m(total_profit)}
Health Score: {portfolio_health_score}/100

Average Credit Score: {approved_df['CreditScore'].mean():.0f}
Average PD: {approved_df['PD'].mean()*100:.2f}%
Average LGD: {approved_df['LGD'].mean()*100:.2f}%

Current Macroeconomic Environment

GDP: {current_gdp:.1f}%
Repo: {current_repo:.2f}%
Inflation: {current_inflation:.1f}%
Unemployment: {current_unemployment:.1f}%

Relevant Data:
{rag_context}

Important Banking Principles

Credit Risk:
• Default Rate
• NPA Rate
• PD
• LGD

Financial Exposure:
• Expected Loss
• LoanShare

Profitability:
• Avg Profit

Expected Loss = PD × LGD × Exposure.

High Expected Loss does NOT necessarily indicate poor credit quality.

Always evaluate Credit Risk before Financial Exposure.

Previous AI Insights:
{chr(10).join(list(st.session_state.feature_insights.values())[:2])}

Question Type:
{intent}
Instruction:
{intent_instruction}
User Question:
{user_question}

Bank Level Recommendations:
{st.session_state.agg_recommendations[:1200]}

Conversation History:
{previous_context}

Rules
• Use only supplied portfolio data.
• Never invent numbers or customer segments.
• If unavailable, reply:
"This information is not available in the current portfolio."
• Show percentages with two decimals.
• Display monetary values in M or B.
• Keep answers concise and executive-friendly.

Examples:

• High Default Rate → Tighten underwriting
• High NPA Rate → Strengthen collections
• High PD → Increase monitoring
• High LGD → Improve collateral quality
• High Expected Loss with low Default Rate → Diversify exposure rather than reduce lending
• Low Default Rate and high profitability → Consider expanding lending

Never recommend reducing exposure solely because Expected Loss is high.
• Keep answers concise and executive-friendly.

Do not confuse these concepts.

Output Format

1. Executive Summary
2. Key Findings
3. Business Interpretation
4. Recommendations
5. Priority
6. Confidence

When comparing segments use Default Rate and NPA Rate.

Classify business impact as one of:
• High Risk / High Return
• High Risk / Low Return
• Low Risk / High Return
• Low Risk / Low Return

Be concise.
"""

    result = call_llm(chatbot_prompt)

    if result['success']:
        st.session_state.chat_history.append({
            "user":user_question,
            "assistant":result['text']
        })
        st.write(result['text'])

    else:
        st.error(result['text'])
        
# ============================================================
# CHAT HISTORY
# ============================================================
st.subheader("Conversation History")

if st.button("Clear Chat"):
    st.session_state.chat_history = []
    st.rerun()

for chat in reversed(st.session_state.chat_history):
    st.markdown(f"**User:** {chat['user']}")
    st.markdown(f"**AI:** {chat['assistant']}")
    st.markdown("---")

st.markdown("---")
st.markdown("Portfolio Insights Generation System")
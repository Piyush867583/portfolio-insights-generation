import requests
import pandas as pd
from datetime import datetime

# ============================================================
# Helper Function
# ============================================================

def fetch_latest_indicator(url):
    """
    Fetch latest available value from World Bank API.
    """
    try:
        response = requests.get(url, timeout=20)
        response.raise_for_status()

        data = response.json()

        if len(data) < 2:
            return None

        for row in data[1]:
            if row["value"] is not None:
                return round(float(row["value"]), 2)

    except Exception as e:
        print(e)

    return None


# ============================================================
# GDP Growth (%)
# ============================================================

GDP_URL = (
    "https://api.worldbank.org/v2/country/IND/"
    "indicator/NY.GDP.MKTP.KD.ZG?format=json"
)

gdp = fetch_latest_indicator(GDP_URL)

if gdp is None:
    gdp = 6.6


# ============================================================
# Inflation (%)
# ============================================================

INFLATION_URL = (
    "https://api.worldbank.org/v2/country/IND/"
    "indicator/FP.CPI.TOTL.ZG?format=json"
)

inflation = fetch_latest_indicator(INFLATION_URL)

if inflation is None:
    inflation = 5.1


# ============================================================
# Unemployment (%)
# ============================================================

UNEMPLOYMENT_URL = (
    "https://api.worldbank.org/v2/country/IND/"
    "indicator/SL.UEM.TOTL.ZS?format=json"
)

unemployment = fetch_latest_indicator(
    UNEMPLOYMENT_URL
)

if unemployment is None:
    unemployment = 5.2


# ============================================================
# Repo Rate
# ============================================================

# RBI currently doesn't expose a simple public API.
# Update this value whenever RBI changes policy.

repo_rate = 5.25


# ============================================================
# Create dataframe
# ============================================================

today = datetime.today().strftime("%d-%m-%Y")

macro_df = pd.DataFrame({
    "Indicator": [
        "GDP",
        "RepoRate",
        "Inflation",
        "Unemployment"
    ],
    "Value": [
        gdp,
        repo_rate,
        inflation,
        unemployment
    ],
    "Unit": [
        "%",
        "%",
        "%",
        "%"
    ],
    "Source": [
        "World Bank",
        "RBI MPC",
        "World Bank",
        "World Bank"
    ],
    "LastUpdated": [
        today,
        today,
        today,
        today
    ]

})

# ============================================================
# Save CSV
# ============================================================
macro_df.to_csv(
    "macro/macro_data.csv",
    index=False
)

print("="*60)
print("MACRO DATA UPDATED")
print("="*60)
print(macro_df)
print("="*60)
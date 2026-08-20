import pandas as pd
import numpy as np
from pathlib import Path

df = pd.read_csv("sample_data.csv")

if 'EL' not in df.columns:
    df['EL'] = df['PD'] * df['LGD'] * df['LoanAmount']

BASE_DIR    = Path(__file__).parent
DATA_PATH   = BASE_DIR / "sample_data.csv"
SEG_OUT     = BASE_DIR / "feature_segments.csv"
IMP_OUT     = BASE_DIR / "feature_importance.csv"

approved_df = df[df['LoanApproved']==1].copy()

print("Approved Loans:", approved_df.shape[0])

remove_cols = [
    'LoanID',
    'ApplicationDate',
    'DefaultFlag',
    'NPAFlag',
    'DPD',
    'PD',
    'LGD',
    'ExpectedLoss',
    'RecoveryAmount',
    'NetProfit',
    'InterestEarned',
    'CollectionEfficiency',
    'RiskScore',
    'RiskBand',
    'CustomerSegment',
    'RegionRiskFactor',
    'ProductRiskFactor',
    'PD',
    'BaseInterestRate',
    'LoanApproved',
    'MonthlyIncome',
    'Vintage',
    'TotalAssets',
    'TotalLiabilities',
    'ApplicationMonth',
    'Age',
    'Experience',
    'MonthlyLoanPayment',
    'LengthOfCreditHistory',
    'JobTenure',
    'LoanDuration',
    'NumberOfDependents',
    'EconomicStress',
    'MaritalStatus',
    'EducationLevel',
    'DebtToIncomeRatio'
]

model_df = approved_df.drop(columns=remove_cols)

model_df = pd.get_dummies(
    model_df,
    drop_first=True
)

y = approved_df['DefaultFlag']
X = model_df

# Random Forest Classifer Algorithm

from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(
    n_estimators=300,
    random_state=42
)

rf.fit(X,y)

importance = pd.DataFrame({

    "Feature": X.columns,
    "Importance": rf.feature_importances_

})

importance = importance.sort_values(
    by='Importance',
    ascending=False
)

#print(importance.head(20))

# XGBoost Algorithm

from xgboost import XGBClassifier

xgb = XGBClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    random_state=42
)

xgb.fit(X, y)

importance_xgb = pd.DataFrame({
    'Feature': X.columns,
    'Importance': xgb.feature_importances_
})

importance_xgb = importance_xgb.sort_values(
    by='Importance',
    ascending=False
)

#print(importance_xgb.head(20))

# Mutual Information Algorithm

from sklearn.feature_selection import mutual_info_classif

mi_scores = mutual_info_classif(X,y,random_state=42)

mi_df = pd.DataFrame({
    'Feature': X.columns,
    'MI_Score': mi_scores
})

mi_df = mi_df.sort_values(
    by='MI_Score',
    ascending=False
)

#print(mi_df.head(20))

# COMBINE ALL FEATURE IMPORTANCES

importance = importance.rename(
    columns={
        "Importance":
        "RF_Importance"
    }
)

importance_xgb = importance_xgb.rename(
    columns={
        "Importance":
        "XGB_Importance"
    }
)

combined = (
    importance
    .merge(
        importance_xgb,
        on="Feature"
    )
    .merge(
        mi_df,
        on="Feature"
    )
)

# Rank each model

combined['RF_Rank'] = (combined['RF_Importance'].rank(ascending=False))

combined['XGB_Rank'] = (combined['XGB_Importance'].rank(ascending=False))

combined['MI_Rank'] = (combined['MI_Score'].rank(ascending=False))

# Final combined score

combined['FinalScore'] = (
    0.4*combined['RF_Rank']
    +
    0.4*combined['XGB_Rank']
    +
    0.2*combined['MI_Rank']
)

combined['FinalRank'] = (
    combined['FinalScore']
    .rank(ascending=True)
)

importance = (combined.sort_values("FinalScore"))

# TOP FEATURES FOR SEGMENTATION

# CONVERT ONE HOT FEATURES BACK

importance['Feature_Group'] = (importance['Feature'].
        str.replace(
        r'_(Tier-1|Tier-2|Tier-3|Home Loan|Personal Loan|Auto Loan|Business Loan|Rent|Own|Mortgage)$',
        '',
        regex=True
    )
)

REMOVE_FROM_FEATURES = [
    "DefaultFlag",
    "PD",
    "LGD",
    "EL",
    "ExpectedLoss",
    "RiskScore",
    "Year",
    "NumberOfCreditInquiries"
]

importance = (importance.sort_values("FinalScore").drop_duplicates("Feature_Group"))

importance = importance[~importance['Feature_Group'].isin(REMOVE_FROM_FEATURES)]

FINAL_FEATURES = (importance.head(15)["Feature_Group"].tolist())

print("\nFinal Features:")
print(FINAL_FEATURES)

## creating bins for feature segmentation.
FEATURE_BINS = {
    'PreviousLoanDefaults': {
        'type': 'binary',
        'labels': {0: 'No Prior Default', 1: 'Prior Default'}
    },
    'PaymentHistory': {
        'type': 'numeric',
        'bins': [70, 85, 90, 95, 98, 100],
        'labels': ['70–85','85–90','90–95','95–98','98–100']
    },
    'LoanAmount': {
    'type': 'numeric',
    'bins': [0,500000,1500000,3000000,7000000,50000000],
    'labels': ['<5L','5L–15L','15L–30L','30L–70L','>70L']
    },
    'CreditCardUtilizationRate': {
        'type': 'numeric',
        'bins': [0, 0.20, 0.40, 0.60, 0.80, 1.01],
        'labels': ['0–20%', '20–40%', '40–60%', '60–80%', '80–100%']
    },
    'TotalDebtToIncomeRatio': {
    'type': 'numeric',
    'bins': [0,0.30,0.50,0.75,1.00,5.00],
    'labels': ['<30%','30–50%','50–75%','75–100%','>100%']
    },
    'SavingsAccountBalance': {
    'type': 'numeric',
    'bins': [0,100000,500000,1000000,2500000,10000000],
    'labels': ['<1L','1L–5L','5L–10L','10L–25L','>25L']
    },
    'UtilityBillsPaymentHistory': {
    'type': 'numeric',
    'bins': [0,0.70,0.80,0.90,0.95,1.01],
    'labels': ['<70%','70–80%','80–90%','90–95%','>95%']
    },
    'BankruptcyHistory': {
        'type': 'binary',
        'labels': {
            0: 'No Bankruptcy',
            1: 'Bankruptcy History'
        }
    },
    'NetWorth': {
    'type': 'numeric',
    'bins': [-10000000,0,500000,2000000,10000000,100000000],
    'labels': ['Negative','0–5L','5L–20L','20L–1Cr','>1Cr']
    },
    'CheckingAccountBalance': {
    'type': 'numeric',
    'bins': [0,50000,150000,300000,700000,5000000],
    'labels': ['<50K','50K–1.5L','1.5L–3L','3L–7L','>7L']
    },
    'InterestRate': {
    'type': 'numeric',
    'bins': [0.06,0.10,0.14,0.18,0.21,0.25],
    'labels': ['6–10%','10–14%','14–18%','18–21%','21–24%']
    },
    'AnnualIncome': {
    'type': 'numeric',
    'bins': [100000,300000,600000,1200000,2500000,5000000],
    'labels': ['1L–3L','3L–6L','6L–12L','12L–25L','25L–50L']
    },
    'MonthlyDebtPayments': {
    'type': 'numeric',
    'bins': [0,10000,25000,50000,100000,500000],
    'labels': ['<10K','10K–25K','25K–50K','50K–1L','>1L']
    },
    'CreditScore': {
    'type': 'numeric',
    'bins': [300,600,650,700,750,900],
    'labels': ['300-600','600-650','650-700','700-750','750-900']
    },
    'ProductType': {
        'type': 'categorical'
    },
    'Region': {
        'type': 'categorical'
    },
    'HomeOwnershipStatus': {
        'type':'categorical'
    }
}

portfolio_default = approved_df['DefaultFlag'].mean()
portfolio_npa = approved_df['NPAFlag'].mean()
portfolio_profit = approved_df['NetProfit'].mean()

importance['Feature'] = importance['Feature_Group']
importance.to_csv(IMP_OUT,index=False)

print(f"Saved feature importance: {IMP_OUT}")

# segment tables
def build_segment_table(adf, feature, cfg):
    """
    Build a performance table for one feature.
    Returns a DataFrame with columns:
        Feature, Segment, Count, Default_Rate, NPA_Rate,
        Avg_PD, Avg_LGD, Total_EL, Avg_Profit
    """
    work = adf.copy()
 
    ftype = cfg['type']
 
    if ftype == 'binary':
        # Map 0/1 to readable labels
        work['_seg'] = work[feature].map(cfg['labels'])
 
    elif ftype == 'numeric':
        work['_seg'] = pd.cut(
        work[feature],
        bins=cfg['bins'],
        labels=cfg['labels'],
        include_lowest=True
        )

        work['_seg'] = work['_seg'].fillna(
            work['_seg'].cat.categories[0]
        )
 
    else:
        # Categorical — use raw value
        work['_seg'] = work[feature].astype(str)
 
    # KPIs per segment
    table = (
        work.groupby('_seg', observed=True)
        .agg(
            Count=('LoanID', 'count'),
            Default_Rate=('DefaultFlag', 'mean'),
            NPA_Rate=('NPAFlag', 'mean'),
            Avg_PD=('PD', 'mean'),
            Avg_LGD=('LGD', 'mean'),
            Total_EL=('EL', 'sum'),
            Avg_Profit=('NetProfit', 'mean')
        )
        .round(4)
        .reset_index()
        .rename(columns={'_seg': 'Segment'})
        .sort_values('Default_Rate', ascending=False)
    )

    table['Default_vs_Portfolio'] = (
        table['Default_Rate'] / portfolio_default
    ).round(2)

    table['Profit_vs_Portfolio'] = (
        table['Avg_Profit'] / portfolio_profit
    ).round(2)

    table['LoanShare'] = (
        table['Count'] /
        table['Count'].sum()
    ).round(4)

    table['RiskRank'] = table['Default_Rate'].rank(
        ascending=False,
        method='dense'
    )

    table['PerformanceFlag'] = np.where(
        table['Default_Rate'] > portfolio_default * 1.5,
        'Poor',
        np.where(
            table['Default_Rate'] < portfolio_default * 0.7,
            'Strong',
            'Average'
        )
    )
 
    # Tag with feature name so all tables can stack
    table.insert(0, 'Feature', feature)
 
    return table

print("\nBuilding segment tables for 15 features...")
 
all_tables = []
 
for feat in FINAL_FEATURES:
 
    if feat not in approved_df.columns:
        print(f"SKIP {feat} — column not in dataset")
        continue
 
    if feat not in FEATURE_BINS:
        print(f"SKIP {feat} - no segmentation rule")
        continue

    cfg = FEATURE_BINS[feat]
    tbl = build_segment_table(approved_df, feat, cfg)
    all_tables.append(tbl)
    print(f"  OK   {feat} — {len(tbl)} segments")

segments_df = pd.concat(all_tables, ignore_index=True)
 
segments_df.to_csv(SEG_OUT, index=False)
 
print(f"\nSaved: {SEG_OUT}")
print(f"Total rows: {len(segments_df)}")

print("\n EDA complete. Run streamlit_app.py next.")
print(f"   feature_segments.csv  → {SEG_OUT}")

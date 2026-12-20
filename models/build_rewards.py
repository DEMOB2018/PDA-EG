import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# =====================================================
# LECTURE
# =====================================================

df = pd.read_excel(
    r"D:\Budget MDP\excel\algeria_macro_data.xlsx"
)

# =====================================================
# NORMALISATION
# =====================================================

positive_vars = [
    "GDP_Growth",
    "FX_Reserves",
    "Current_Account"
]

negative_vars = [
    "Inflation",
    "External_Debt"
]

scaler = MinMaxScaler()

for col in positive_vars:
    df[col + "_N"] = scaler.fit_transform(df[[col]])

for col in negative_vars:
    df[col + "_N"] = scaler.fit_transform(df[[col]])

# =====================================================
# SCORE MACRO
# =====================================================

df["Reward"] = (

      0.30 * df["GDP_Growth_N"]

    + 0.25 * df["FX_Reserves_N"]

    + 0.25 * df["Current_Account_N"]

    - 0.10 * df["Inflation_N"]

    - 0.10 * df["External_Debt_N"]

)

print(
    df[
        [
            "Year",
            "Reward"
        ]
    ]
)

df.to_excel(
    "outputs/macro_rewards.xlsx",
    index=False
)

print(
    "\nExport termine : outputs/macro_rewards.xlsx"
)
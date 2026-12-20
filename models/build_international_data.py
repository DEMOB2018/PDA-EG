import pandas as pd
import numpy as np

# ==============================
# 1. Lire les données Algérie
# ==============================

alg = pd.read_excel(
    r"D:\Budget MDP\excel\algeria_macro_data.xlsx"
)

alg["Country"] = "Algeria"
alg["Data_Type"] = "Real"

# Colonnes à garder
cols = [
    "Year",
    "Country",
    "Oil_Price",
    "GDP_Growth",
    "Inflation",
    "FX_Reserves",
    "Exchange_Rate",
    "External_Debt",
    "Current_Account",
    "Data_Type"
]

alg = alg[cols]

# ==============================
# 2. Générer Norway + Saudi fictifs
# ==============================

np.random.seed(42)

rows = []

for _, row in alg.iterrows():

    year = row["Year"]
    oil_price = row["Oil_Price"]

    # Norway simulé
    rows.append({
        "Year": year,
        "Country": "Norway",
        "Oil_Price": oil_price,
        "GDP_Growth": np.random.normal(2.5, 0.8),
        "Inflation": np.random.normal(2.0, 0.5),
        "FX_Reserves": np.random.normal(300, 25),
        "Exchange_Rate": np.random.normal(8.0, 0.3),
        "External_Debt": np.random.normal(40, 4),
        "Current_Account": np.random.normal(12, 3),
        "Data_Type": "Simulated"
    })

    # Saudi Arabia simulé
    rows.append({
        "Year": year,
        "Country": "Saudi_Arabia",
        "Oil_Price": oil_price,
        "GDP_Growth": np.random.normal(4.0, 1.5),
        "Inflation": np.random.normal(2.5, 0.8),
        "FX_Reserves": np.random.normal(500, 40),
        "Exchange_Rate": 3.75,
        "External_Debt": np.random.normal(25, 4),
        "Current_Account": np.random.normal(15, 6),
        "Data_Type": "Simulated"
    })

simulated = pd.DataFrame(rows)

# ==============================
# 3. Fusionner Algérie + pays simulés
# ==============================

international = pd.concat(
    [alg, simulated],
    ignore_index=True
)

international = international.sort_values(
    ["Year", "Country"]
)

# ==============================
# 4. Export Excel
# ==============================

international.to_excel(
    r"D:\Budget MDP\excel\international_macro_data.xlsx",
    sheet_name="Data",
    index=False
)

print("Export terminé : D:\\Budget MDP\\excel\\international_macro_data.xlsx")
print(international.head(15))
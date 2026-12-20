import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from hmmlearn.hmm import GaussianHMM


# =====================================================
# 1. CHARGEMENT DES DONNEES
# =====================================================

df = pd.read_excel(
    r"D:\Budget MDP\excel\algeria_macro_data.xlsx"
)


# =====================================================
# 2. VARIABLES HMM
# =====================================================

features = [
    "Oil_Price",
    "GDP_Growth",
    "Inflation",
    "FX_Reserves",
    "Exchange_Rate",
    "External_Debt",
    "Current_Account"
]


# =====================================================
# 3. NETTOYAGE
# =====================================================

df = df.dropna(subset=features)

print("\nNombre d'observations :", len(df))


# =====================================================
# 4. NORMALISATION
# =====================================================

scaler = StandardScaler()

X = scaler.fit_transform(
    df[features]
)


# =====================================================
# 5. HMM
# =====================================================

model = GaussianHMM(
    n_components=4,
    covariance_type="full",
    n_iter=1000,
    random_state=42
)

model.fit(X)

hidden_states = model.predict(X)

df["HMM_Regime"] = hidden_states


# =====================================================
# 6. RESULTATS
# =====================================================

print("\nRegimes detectes :\n")

print(
    df[
        [
            "Year",
            "State",
            "HMM_Regime"
        ]
    ]
)


# =====================================================
# 7. EXPORT
# =====================================================

df.to_excel(
    "outputs/hmm_regimes_real.xlsx",
    index=False
)

print(
    "\nExport termine : outputs/hmm_regimes_real.xlsx"

)

regime_summary = df.groupby("HMM_Regime")[features].mean()

print("\nProfil moyen des regimes HMM :")
print(regime_summary)

regime_summary.to_excel(
    "outputs/hmm_regime_summary.xlsx"
)

regime_names = {
    0: "Stress_budgetaire",
    1: "Consolidation_macro",
    2: "Expansion_petroliere",
    3: "Reprise_reequilibrage"
}

df["Regime_Name"] = df["HMM_Regime"].map(regime_names)

df.to_excel(
    "outputs/hmm_regimes_interpretes.xlsx",
    index=False
)

# =====================================================
# 8. MATRICE DE TRANSITION DES REGIMES HMM
# =====================================================

regimes = sorted(df["HMM_Regime"].unique())

transition_counts = pd.DataFrame(
    0,
    index=regimes,
    columns=regimes
)

for t in range(len(df) - 1):
    i = df.loc[t, "HMM_Regime"]
    j = df.loc[t + 1, "HMM_Regime"]
    transition_counts.loc[i, j] += 1

transition_matrix = transition_counts.div(
    transition_counts.sum(axis=1),
    axis=0
).fillna(0)

print("\nMatrice des transitions observees :")
print(transition_counts)

print("\nMatrice de transition probabiliste :")
print(transition_matrix)

transition_counts.to_excel(
    "outputs/hmm_transition_counts.xlsx"
)

transition_matrix.to_excel(
    "outputs/hmm_transition_matrix.xlsx"
)

df["Regime_Transition"] = (
    df["HMM_Regime"] != df["HMM_Regime"].shift(1)
)

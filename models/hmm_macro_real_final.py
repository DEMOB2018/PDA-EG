import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from hmmlearn.hmm import GaussianHMM

from pathlib import Path

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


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

df = df.sort_values("Year").reset_index(drop=True)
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
    n_components=2,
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
# 6. PROFIL MOYEN DES REGIMES
# =====================================================

regime_summary = df.groupby("HMM_Regime")[features].mean()

#regime_summary["Regime_Name"] = regime_summary.index.map(regime_names)

print("\nProfil moyen des regimes HMM :")
print(regime_summary)

regime_names = {
    0: "Expansion macroéconomique",
    1: "Stabilisation / régime post-choc"
}

df["Regime_Name"] = df["HMM_Regime"].map(regime_names)


# =====================================================
# 7. MATRICE DE TRANSITION DES REGIMES HMM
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


# =====================================================
# 8. EXPORT
# =====================================================

df.to_excel(OUTPUT_DIR / "hmm_regimes_real_final.xlsx", index=False)
df.to_excel(OUTPUT_DIR / "hmm_regimes_interpretes.xlsx", index=False)

regime_summary.to_excel(
    OUTPUT_DIR / "hmm_regime_summary_final.xlsx"
)

transition_counts.to_excel(
    OUTPUT_DIR / "hmm_transition_counts_final.xlsx"
)

transition_matrix.to_excel(
    OUTPUT_DIR / "hmm_transition_matrix_final.xlsx"
)

print("\nExports termines dans le dossier outputs.")


import pandas as pd
import numpy as np

from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

import matplotlib.pyplot as plt
from pathlib import Path


# =========================
# LECTURE DONNÉES
# =========================

df = pd.read_excel(
    "data/macroeconomic/algeria_macro_data.xlsx",
    sheet_name="Macro_Data"
)

# =========================
# VARIABLES OBSERVÉES
# =========================

features = [
    "GDP_Growth",
    "Inflation",
    "Budget_Deficit",
    "FX_Reserves",
    "Debt_GDP",
    "Oil_Price"
]
# Supprimer les lignes incomplètes pour le HMM
df_hmm = df.dropna(subset=features).copy()

print("\nNombre de lignes utilisées par le HMM :")
print(len(df_hmm))

X = df_hmm[features].values


# =========================
# NORMALISATION
# =========================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# =========================
# HMM
# =========================

model = GaussianHMM(
    n_components=4,
    covariance_type="full",
    n_iter=1000,
    random_state=42
)

model.fit(X_scaled)
hidden_states = model.predict(X_scaled)

df_hmm["Hidden_State"] = hidden_states
regime_names = {
    0: "Transition",
    1: "Crise",
    2: "Stabilite",
    3: "Reprise"
}

df_hmm["HMM_Regime"] = df_hmm["Hidden_State"].map(regime_names)

print("\nRégimes HMM interprétés :")
print(df_hmm[["Year", "Hidden_State", "HMM_Regime"]])
# =========================
# AFFICHAGE
# =========================

print("\nÉtats cachés détectés :")
print(df_hmm[["Year", "Hidden_State"]])
print("\nMatrice de transition HMM :")
print(model.transmat_)

print("\nProbabilités initiales :")
print(model.startprob_)

# =========================
# VISUALISATION
# =========================

plt.figure(figsize=(12, 4))
plt.plot(
    df_hmm["Year"],
    hidden_states,
    marker="o",
    linewidth=2
)

plt.xlabel("Année")
plt.ylabel("État caché")

plt.title("Régimes cachés estimés par HMM")

plt.grid(True)

output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

output_file = output_dir / "hmm_hidden_states.png"

plt.tight_layout()
plt.savefig(output_file, dpi=300)

print(f"\nGraphique exporté vers : {output_file}")

plt.close()

output_excel = "outputs/hmm_regime_results.xlsx"

transmat_df = pd.DataFrame(model.transmat_)
startprob_df = pd.DataFrame({
    "Hidden_State": range(len(model.startprob_)),
    "Initial_Probability": model.startprob_
})

with pd.ExcelWriter(output_excel, engine="openpyxl") as writer:
    df_hmm.to_excel(writer, sheet_name="HMM_Regimes", index=False)
    transmat_df.to_excel(writer, sheet_name="HMM_Transition_Matrix", index=False)
    startprob_df.to_excel(writer, sheet_name="HMM_Start_Probabilities", index=False)

print(f"\nRésultats HMM exportés vers : {output_excel}")
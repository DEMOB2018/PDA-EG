import pandas as pd
from sklearn.preprocessing import StandardScaler
from hmmlearn.hmm import GaussianHMM
from pathlib import Path


# =====================================================
# 1. LECTURE DES DONNEES INTERNATIONALES REELLES
# =====================================================

df = pd.read_excel(
    r"D:\Budget MDP\excel\international_macro_data_real.xlsx"
)

df = df[df["Country"] == "Saudi_Arabia"].copy()

features = [
    "GDP_Growth",
    "Inflation",
    "Government_Debt",
    "Current_Account"
]


# =====================================================
# 2. HMM Saudi Arabia
# =====================================================

results = []
summaries = []

for country in df["Country"].unique():
    print("\n" + "=" * 50)
    print(country)
    print("=" * 50)

    data_country = (
        df[df["Country"] == country]
        .copy()
        .sort_values("Year")
    )

    data_country = data_country.dropna(subset=features)

    print("Nombre d'observations :", len(data_country))

    if len(data_country) < 20:
        print("Pays ignore : pas assez d'observations")
        continue

    scaler = StandardScaler()
    X = scaler.fit_transform(data_country[features])

    model = GaussianHMM(
        n_components=2,
        covariance_type="diag",
        n_iter=2000,
        random_state=42
    )

    model.fit(X)

    data_country["HMM_Regime"] = model.predict(X)

   # Profil moyen des états statistiques
profile = (
    data_country
    .groupby("HMM_Regime")[features]
    .mean()
)

print("\nProfil moyen brut des états HMM :")
print(profile)

# Chronologie de chaque état
chronology = (
    data_country
    .groupby("HMM_Regime")["Year"]
    .agg(["min", "max", "count"])
)

print("\nChronologie des états HMM :")
print(chronology)

# Identifier le régime présent à partir de 2005
post_2005_regime = (
    data_country.loc[data_country["Year"] >= 2005, "HMM_Regime"]
    .mode()
    .iloc[0]
)

other_regime = [
    regime
    for regime in data_country["HMM_Regime"].unique()
    if regime != post_2005_regime
][0]

regime_names = {
    post_2005_regime: "Expansion macroéconomique",
    other_regime: "Consolidation macroéconomique"
}

data_country["Regime_Name"] = (
    data_country["HMM_Regime"]
    .map(regime_names)
)

print("\nRégimes avec interprétation économique :")
print(
    data_country[
        ["Year", "Country", "HMM_Regime", "Regime_Name"]
    ]
)

profile_named = (
    data_country
    .groupby("Regime_Name")[features]
    .mean()
)
print("\nProfil moyen par régime économique :")
print(profile_named)

# Ajouter les résultats aux listes avant la concaténation finale
results.append(data_country.copy())

profile_export = profile_named.reset_index()
profile_export["Country"] = country
summaries.append(profile_export)



# =====================================================
# 3. EXPORT
# =====================================================

from pathlib import Path

output_dir = Path(r"D:\Budget MDP\outputs")
output_dir.mkdir(parents=True, exist_ok=True)

if not results:
    raise RuntimeError("Aucun résultat HMM n'a été produit.")

if not summaries:
    raise RuntimeError("Aucun profil moyen n'a été produit.")

final = pd.concat(results, ignore_index=True)
summary = pd.concat(summaries, ignore_index=True)

final.to_excel(
    output_dir / "hmm_saudi_final.xlsx",
    index=False
)

summary.to_excel(
    output_dir / "hmm_saudi_final_summary.xlsx",
    index=False
)

print("\nExports terminés :")
print(output_dir / "hmm_saudi_final.xlsx")
print(output_dir / "hmm_saudi_final_summary.xlsx")

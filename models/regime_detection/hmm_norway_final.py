import pandas as pd
from sklearn.preprocessing import StandardScaler
from hmmlearn.hmm import GaussianHMM


# =====================================================
# 1. LECTURE DES DONNEES INTERNATIONALES REELLES
# =====================================================

df = pd.read_excel(
    r"D:\Budget MDP\excel\international_macro_data_real.xlsx"
)

df = df[df["Country"] == "Norway"].copy()

features = [
    "GDP_Growth",
    "Inflation",
    "Government_Debt",
    "Current_Account"
]


# =====================================================
# 2. HMM Norway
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

    profile = (
        data_country
        .groupby("HMM_Regime")[features]
        .mean()
    )

    profile["Country"] = country

    print("\nRegimes detectes :")
    print(data_country[["Year", "Country", "HMM_Regime"]])

    print("\nProfil moyen des regimes :")
    print(profile)

    results.append(data_country)
    summaries.append(profile.reset_index())


# =====================================================
# 3. EXPORT
# =====================================================

final = pd.concat(results, ignore_index=True)
summary = pd.concat(summaries, ignore_index=True)

final.to_excel(
    "outputs/hmm_norway_final.xlsx",
    index=False
)

summary.to_excel(
    "outputs/hmm_norway_final_summary.xlsx",
    index=False
)

print("\nExports termines :")
print("outputs/hmm_norway_final.xlsx")
print("outputs/hmm_norway_final_summary.xlsx")
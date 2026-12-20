import pandas as pd
from sklearn.preprocessing import StandardScaler
from hmmlearn.hmm import GaussianHMM

df = pd.read_excel(
    r"D:\Budget MDP\excel\international_macro_data.xlsx",
    sheet_name="Data"
)

features = [
    "Oil_Price",
    "GDP_Growth",
    "Inflation",
    "FX_Reserves",
    "Exchange_Rate",
    "External_Debt",
    "Current_Account"
]

results = []

for country in df["Country"].unique():

    data_country = df[df["Country"] == country].copy()
    data_country = data_country.sort_values("Year")
    data_country = data_country.dropna(subset=features)

    if len(data_country) < 15:
        print(f"{country} ignore : pas assez d'observations")
        continue

    scaler = StandardScaler()
    X = scaler.fit_transform(data_country[features])

    model = GaussianHMM(
        n_components=4,
        covariance_type="full",
        n_iter=1000,
        random_state=42
    )

    model.fit(X)

    data_country["HMM_Regime"] = model.predict(X)

    summary = data_country.groupby("HMM_Regime")[features].mean()
    summary["Country"] = country

    results.append(data_country)

    print("\n==============================")
    print(country)
    print("==============================")
    print(data_country[["Year", "Country", "HMM_Regime"]])
    print("\nProfil moyen des regimes :")
    print(summary)

final = pd.concat(results)

final.to_excel(
    "outputs/international_regimes.xlsx",
    index=False
)

print("\nExport termine : outputs/international_regimes.xlsx")
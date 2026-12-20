import pandas as pd

file = r"D:\Budget MDP\excel\dataset_WEO.xlsx"

df = pd.read_excel(file)

countries = {
    "DZA": "Algeria",
    "NOR": "Norway",
    "SAU": "Saudi_Arabia"
}

indicators = {
    "NGDP_RPCH": "GDP_Growth",
    "PCPIPCH": "Inflation",
    "BCA_NGDPD": "Current_Account",
    "GGXWDG_NGDP": "Government_Debt"
}

years = list(range(1997, 2026))

rows = []

for code, country in countries.items():

    for ind_code, var_name in indicators.items():

        pattern = f"{code}.{ind_code}.A"

        row = df[df["SERIES_CODE"] == pattern]

        if row.empty:
            print("Introuvable :", pattern)
            continue

        row = row.iloc[0]

        for year in years:
            rows.append({
                "Country": country,
                "Year": year,
                "Variable": var_name,
                "Value": row.get(year)
            })

long_df = pd.DataFrame(rows)

wide_df = (
    long_df
    .pivot_table(
        index=["Country", "Year"],
        columns="Variable",
        values="Value"
    )
    .reset_index()
)

wide_df.to_excel(
    r"D:\Budget MDP\excel\international_macro_data_real.xlsx",
    index=False
)

print(wide_df.head(20))
print("\nExport termine : D:\\Budget MDP\\excel\\international_macro_data_real.xlsx")
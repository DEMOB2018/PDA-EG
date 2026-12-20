import sdmx
import pandas as pd


def load_imf_cpi(country="DZA", start_year=1997):

    IMF_DATA = sdmx.Client("IMF_DATA")

    data_msg = IMF_DATA.data(
        "CPI",
        key=f"{country}.CPI.CP01.IX.M",
        params={
            "startPeriod": start_year
        }
    )

    cpi = sdmx.to_pandas(data_msg)

    return cpi

def cpi_to_annual_inflation(cpi):

    df = cpi.reset_index()

    df = df[
        [
            "TIME_PERIOD",
            "value"
        ]
    ].copy()

    df["Year"] = (
        df["TIME_PERIOD"]
        .astype(str)
        .str[:4]
        .astype(int)
    )

    annual_cpi = (
        df.groupby("Year")
        .agg(
            CPI=("value", "mean"),
            N_Months=("value", "count")
        )
        .reset_index()
    )

    annual_cpi = annual_cpi[
        annual_cpi["N_Months"] == 12
    ].copy()

    annual_cpi["Inflation"] = (
        annual_cpi["CPI"]
        .pct_change()
        * 100
    )

    annual_cpi = annual_cpi[
        annual_cpi["Year"] <= 2024
    ].copy()

    return annual_cpi[
        [
            "Year",
            "Inflation"
        ]
    ].dropna()

def cpi_to_monthly_inflation(cpi):

    df = cpi.reset_index()

    df = df[
        [
            "TIME_PERIOD",
            "value"
        ]
    ].copy()

    df["Monthly_Inflation"] = (
        df["value"]
        .pct_change()
        * 100
    )

    return df.dropna()

    
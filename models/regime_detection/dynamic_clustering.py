import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans


def detect_dynamic_regimes(
    df_obs,
    variables,
    window_size=10,
    n_regimes=3,
    random_state=42
):

    results = []

    for start in range(
        0,
        len(df_obs) - window_size + 1
    ):

        window_df = (
            df_obs.iloc[
                start:start + window_size
            ]
            .dropna(
                subset=variables
            )
            .copy()
        )

        if len(window_df) < n_regimes:
            continue

        X = window_df[
            variables
        ].values

        scaler = StandardScaler()

        X_scaled = scaler.fit_transform(
            X
        )

        kmeans = KMeans(
            n_clusters=n_regimes,
            random_state=random_state,
            n_init=10
        )

        regimes = kmeans.fit_predict(
            X_scaled
        )

        window_df[
            "Dynamic_Regime"
        ] = regimes

        window_df[
            "Window_Start"
        ] = window_df[
            "Year"
        ].iloc[0]

        window_df[
            "Window_End"
        ] = window_df[
            "Year"
        ].iloc[-1]

        results.append(

            window_df[[
                "Year",
                "Dynamic_Regime",
                "Window_Start",
                "Window_End"
            ]]

        )

    df_dynamic = pd.concat(
        results,
        ignore_index=True
    )

    return df_dynamic
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def detect_regimes_kmeans(
        df_obs,
        variables,
        n_regimes=2):

    df_clean = (
        df_obs
        .dropna(
            subset=variables
        )
        .copy()
    )

    X = df_clean[
        variables
    ].values

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(
        X
    )

    kmeans = KMeans(
        n_clusters=n_regimes,
        random_state=42,
        n_init=10
    )

    regimes = kmeans.fit_predict(
        X_scaled
    )

    df_regimes = df_clean.copy()

    df_regimes["Regime"] = regimes

    return df_regimes, kmeans
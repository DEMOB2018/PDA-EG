import pandas as pd
import numpy as np

df = pd.read_excel(
    "outputs/hmm_international_real_regimes.xlsx"
)

for country in df["Country"].unique():

    d = (
        df[df["Country"] == country]
        .sort_values("Year")
    )

    states = d["HMM_Regime"].values

    P = pd.crosstab(
        pd.Series(states[:-1]),
        pd.Series(states[1:])
    )

    P = P.div(P.sum(axis=1), axis=0)

    print("\n")
    print("="*50)
    print(country)
    print("="*50)
    print(P)



    # =====================================================
    # DISTRIBUTION STATIONNAIRE
    # =====================================================

    P_np = P.values

    eigvals, eigvecs = np.linalg.eig(P_np.T)

    idx = np.argmin(
        np.abs(eigvals - 1)
    )

    pi = eigvecs[:, idx].real

    pi = pi / pi.sum()

    print("\nDistribution stationnaire :")

    for regime, prob in zip(P.index, pi):
        print(f"Regime {regime} : {prob:.4f}")

    # =====================================================
    # INDICE DE STABILITE
    # =====================================================

    stability_index = np.trace(P_np) / len(P_np)

    print("\nIndice de stabilite :")
    print(round(stability_index, 4))

P.to_excel(
    f"outputs/{country}_transition_matrix.xlsx"
)
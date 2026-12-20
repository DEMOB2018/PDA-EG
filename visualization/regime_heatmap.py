import matplotlib.pyplot as plt
import pandas as pd


def plot_regime_heatmap(df_regimes):

    variables = [
        "Inflation",
        "GDP_Growth",
        "Deficit",
        "Reserves",
        "Oil_Price"
    ]

    regime_means = (
        df_regimes
        .groupby("Regime")[variables]
        .mean()
    )

    plt.figure(figsize=(10,6))

    plt.imshow(
        regime_means,
        aspect="auto"
    )

    plt.colorbar()

    plt.xticks(
        range(len(variables)),
        variables,
        rotation=45
    )

    plt.yticks(
        range(len(regime_means.index)),
        regime_means.index
    )

    #plt.title(
   #     "Profil macroéconomique des régimes"
    #)

    plt.tight_layout()

    plt.savefig(
        "outputs/regime_macro_heatmap.png",
        dpi=300
    )

    plt.close()

    print("Heatmap des régimes exportée.")
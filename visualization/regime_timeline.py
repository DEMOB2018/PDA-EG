import matplotlib.pyplot as plt


def plot_regime_timeline(df_regimes):

    plt.figure(figsize=(14,6))

    plt.plot(
        df_regimes["Year"],
        df_regimes["Regime"],
        marker="o"
    )

   # plt.title(
   #     "Évolution des régimes macroéconomiques"
    #)

    plt.xlabel("Année")

    plt.ylabel("Régime")

    plt.grid(True)

    plt.savefig(
        "outputs/regime_timeline.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Timeline des régimes exportée.")
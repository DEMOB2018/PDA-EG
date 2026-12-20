import matplotlib.pyplot as plt


def plot_policy_frontier(df_results):

    plt.figure(figsize=(10,6))

    plt.scatter(
        df_results["Volatility"],
        df_results["Mean_Return"],
        s=200
    )

    for _, row in df_results.iterrows():

        plt.text(
            row["Volatility"],
            row["Mean_Return"],
            row["Policy"]
        )

    plt.xlabel("Risque (Volatilité)")

    plt.ylabel("Rendement moyen")

    #plt.title(
     #   "Frontière risque / rendement des politiques"
    #)

    plt.grid(True)

    plt.savefig(
        "outputs/policy_risk_return_frontier.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Frontière risque/rendement exportée.")
import matplotlib.pyplot as plt


def plot_dynamic_regimes(df_dynamic_regimes):

    plt.figure(figsize=(14, 6))

    scatter = plt.scatter(
        df_dynamic_regimes["Year"],
        df_dynamic_regimes["Window_Start"],
        c=df_dynamic_regimes["Dynamic_Regime"],
        s=80
    )

    cbar = plt.colorbar(scatter)

    cbar.set_ticks([0,1,2])

    cbar.set_ticklabels([
        "Reprise",
        "Stress",
        "Expansion"
    ])

    cbar.set_label(
        "Regime macroeconomique"
    )

    plt.xlabel("Annee")
    plt.ylabel("Debut de fenetre")
    #plt.title("Evolution dynamique des regimes macroeconomiques")

    plt.grid(True)

    plt.savefig(
        "outputs/dynamic_regimes_plot.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Graphique des regimes dynamiques exporte.")
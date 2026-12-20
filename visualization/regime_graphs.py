import matplotlib.pyplot as plt

def plot_kmeans_regimes(df_regimes):

    plt.figure(figsize=(12,5))

    plt.scatter(
    df_regimes["Year"],
    df_regimes["Regime"],
    s=100
) 

    plt.yticks(
    [0,1,2],
    [
        "0 : Stabilisation",
        "1 : Stress",
        "2 : Boom pétrolier"
    ]
)

    plt.xlabel("Année")
    plt.ylabel("Régime")

    #plt.title(
      #  "Régimes KMeans par année"
   # )

    plt.grid()

    plt.savefig(
        "outputs/kmeans_regimes.png"
    )

    plt.close()

    print(
        "Graphique KMeans exporté."
    )

import pandas as pd


def plot_kmeans_centroids(kmeans_model, variables):

    import pandas as pd
    import matplotlib.pyplot as plt
    from pathlib import Path

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    centroids = pd.DataFrame(
        kmeans_model.cluster_centers_,
        columns=variables
    )

    ax = centroids.T.plot(
        kind="bar",
        figsize=(10, 6)
    )

    ax.set_xlabel("Variables macroeconomiques")
    ax.set_ylabel("Valeur standardisee")
    ax.legend(
        title="Regime KMeans",
        labels=["0 : Stabilisation", "1 : Stress", "2 : Boom_petrolier"]
    )

    plt.xticks(rotation=45, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output_dir / "kmeans_centroids.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def plot_hmm_states(
        years,
        hidden_states):

    plt.figure(figsize=(12,5))

    plt.plot(
        years,
        hidden_states,
        marker="o"
    )

    plt.xlabel("Année")
    plt.ylabel("État HMM")

    #plt.title(
       # "États cachés HMM"
   # )

    plt.grid()

    plt.savefig(
        "outputs/hmm_states.png"
    )

    plt.close()


def plot_dynamic_mc(mc_dynamic):

    import matplotlib.pyplot as plt
    import pandas as pd
    from pathlib import Path

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    start_year = 2026

    years = list(
        range(
            start_year,
            start_year + mc_dynamic.shape[1]
        )
    )

    probas = []

    for col in mc_dynamic.columns:

        states_t = mc_dynamic[col]

        probas.append([
            (states_t == 0).mean(),
            (states_t == 1).mean(),
            (states_t == 2).mean()
        ])

    df = pd.DataFrame(
        probas,
        columns=["Reprise", "Stress", "Expansion"]
    )

    df["Year"] = years

    plt.figure(figsize=(11, 6))

    plt.plot(df["Year"], df["Reprise"], marker="o", label="P(Reprise)")
    plt.plot(df["Year"], df["Stress"], marker="o", label="P(Stress)")
    plt.plot(df["Year"], df["Expansion"], marker="o", label="P(Expansion)")

    plt.xlabel("Annee")
    plt.ylabel("Probabilite")
    plt.ylim(0, 1)
    plt.grid(alpha=0.3)
    plt.legend()

    plt.tight_layout()

    plt.savefig(
        output_dir / "dynamic_mc.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Monte Carlo dynamique exporte.")


def plot_dynamic_rl(learned_policy_dynamic):

    import matplotlib.pyplot as plt
    from pathlib import Path

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    states = learned_policy_dynamic["State"]
    q_values = learned_policy_dynamic["Q_Value"]
    actions = learned_policy_dynamic["Best_Action"]

    fig, ax = plt.subplots(figsize=(10,6))

    bars = ax.bar(
        states,
        q_values
    )

    for i, bar in enumerate(bars):

        ax.text(
            bar.get_x()+bar.get_width()/2,
            bar.get_height(),
            actions.iloc[i],
            ha='center',
            va='bottom',
            fontsize=11
        )

    ax.set_xlabel(
        "Régime macroéconomique"
    )

    ax.set_ylabel(
        "Q-value maximale"
    )

    ax.grid(
        axis='y',
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        output_dir/"dynamic_rl.png",
        dpi=300,
        bbox_inches='tight'
    )

    plt.close()

    print(
        "RL dynamique exporté."
    )

def plot_regime_forecast(forecast_df):

    import matplotlib.pyplot as plt
    from pathlib import Path

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    plt.figure(figsize=(11,6))

    plt.plot(
        forecast_df["Year"],
        forecast_df["P_Reprise"],
        marker="o",
        linewidth=2,
        label="P(Reprise)"
    )

    plt.plot(
        forecast_df["Year"],
        forecast_df["P_Stress"],
        marker="o",
        linewidth=2,
        label="P(Stress)"
    )

    plt.plot(
        forecast_df["Year"],
        forecast_df["P_Expansion"],
        marker="o",
        linewidth=2,
        label="P(Expansion)"
    )

    plt.xlabel("Année")
    plt.ylabel("Probabilité")

    plt.ylim(0,1)

    plt.grid(alpha=0.3)

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        output_dir/"regime_forecast.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        "Prévision prospective exportée."
    )

def plot_scenario_comparison(
        base_df,
        oil_df,
        shock_df):

    import matplotlib.pyplot as plt
    from pathlib import Path

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    plt.figure(figsize=(12,6))

    plt.plot(
        base_df["Year"],
        base_df["P_Stress"],
        marker="o",
        linewidth=2,
        label="Base"
    )

    plt.plot(
        oil_df["Year"],
        oil_df["P_Stress"],
        marker="o",
        linewidth=2,
        label="Pétrole élevé"
    )

    plt.plot(
        shock_df["Year"],
        shock_df["P_Stress"],
        marker="o",
        linewidth=2,
        label="Choc pétrolier"
    )

    plt.xlabel(
        "Année"
    )

    plt.ylabel(
        "P(Stress)"
    )

    plt.ylim(
        0,
        1
    )

    plt.grid(
        alpha=0.3
    )

    plt.legend()

    plt.text(
        base_df["Year"].iloc[-1] + 0.1,
        base_df["P_Stress"].iloc[-1],
        f"{base_df['P_Stress'].iloc[-1]:.2f}",
        fontsize=9
    )

    plt.text(
        oil_df["Year"].iloc[-1] + 0.1,
        oil_df["P_Stress"].iloc[-1],
        f"{oil_df['P_Stress'].iloc[-1]:.2f}",
        fontsize=9
    )

    plt.text(
        shock_df["Year"].iloc[-1] + 0.1,
        shock_df["P_Stress"].iloc[-1],
        f"{shock_df['P_Stress'].iloc[-1]:.2f}",
        fontsize=9
    )

    plt.tight_layout()

    plt.savefig(
        output_dir /
        "scenario_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        "Comparaison scénarios exportée."
    )
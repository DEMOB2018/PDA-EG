import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def plot_markov_distributions(states, xn, pi, final_freq):
    values_mc = [final_freq[s] for s in states]

    plt.figure(figsize=(10, 6))
    x = range(len(states))

    plt.bar(x, xn, width=0.25, label="Horizon", align="center")
    plt.bar([i + 0.25 for i in x], pi, width=0.25, label="Stationnaire")
    plt.bar([i + 0.50 for i in x], values_mc, width=0.25, label="Monte Carlo")

    plt.xticks([i + 0.25 for i in x], states)
    plt.ylabel("Probabilité")
    #plt.title("Comparaison des distributions Markov")
    plt.legend()
    plt.annotate(
    "Politique prudente\nmais stagnation élevée",
    xy=(60, 613),
    xytext=(62, 620),
    arrowprops=dict(arrowstyle="->"),
    fontsize=9,
    bbox=dict(boxstyle="round", alpha=0.2)
)

    plt.annotate(
        "Compromis\nrisque/rendement",
        xy=(78, 673),
        xytext=(72, 660),
        arrowprops=dict(arrowstyle="->"),
        fontsize=9,
        bbox=dict(boxstyle="round", alpha=0.2)
    )

    plt.annotate(
        "Politique agressive\nmais transformation structurelle",
        xy=(82.5, 694),
        xytext=(74, 688),
        arrowprops=dict(arrowstyle="->"),
        fontsize=9,
        bbox=dict(boxstyle="round", alpha=0.2)
     )
    plt.tight_layout()

    output_file = OUTPUT_DIR / "markov_distributions.png"
    plt.savefig(output_file, dpi=300)
    plt.close()

    print(f"Graphique exporté vers : {output_file}")
from pathlib import Path
import matplotlib.pyplot as plt

def plot_optimal_policy(states, values, policy):

    BASE_DIR = Path(__file__).resolve().parent.parent
    output_dir = BASE_DIR / "outputs"
    output_dir.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(8,5))

    bars = ax.bar(states, values)

    for i, bar in enumerate(bars):

        ax.text(
            bar.get_x()+bar.get_width()/2,
            bar.get_height(),
            policy[i],
            ha="center",
            va="bottom"
        )

    # PAS DE TITRE ICI
    # ax.set_title(...)

    ax.set_ylabel(
        "Valeur Bellman"
    )

    output_file = (
        output_dir /
        "optimal_policy.png"
    )

    plt.tight_layout()

    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    print(
        f"Export réel : {output_file}"
    )

    plt.close()


def plot_gamma_policy_sensitivity(gammas, states, policies):

    import matplotlib.pyplot as plt
    from pathlib import Path

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    offsets = {
        "Crise": -0.06,
        "Transition": -0.02,
        "Stabilite": 0.02,
        "Expansion": 0.06
    }

    action_to_number = {
        "Austerity": 0,
        "Stimulus": 1,
        "Invest": 2,
        "Save": 3
    }

    plt.figure(figsize=(9, 5))

    for state in states:

        y_values = [
            action_to_number[policy[state]]
            for policy in policies
        ]

        y_values_offset = [
            value + offsets[state]
            for value in y_values
        ]

        plt.plot(
            gammas,
            y_values_offset,
            marker="o",
            label=state
        )

    plt.yticks(
        [0, 1, 2, 3],
        ["Austerity", "Stimulus", "Invest", "Save"]
    )

    plt.xlabel("Gamma")
    plt.ylabel("Action optimale")
    #plt.title("Sensibilité de la politique optimale au facteur gamma")
    plt.grid(True, alpha=0.3)
    plt.legend()

    output_file = output_dir / "gamma_policy_sensitivity.png"

    plt.tight_layout()
    plt.savefig(output_file, dpi=300)

    print(f"Graphique sensibilité gamma exporté vers : {output_file}")

    plt.close()

def plot_q_heatmap(q_df):

    import matplotlib.pyplot as plt
    import numpy as np
    from pathlib import Path

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    pivot = q_df.pivot(
        index="State",
        columns="Action",
        values="Q_Value"
    )

    q_values = pivot.values

    plt.figure(figsize=(9, 5))

    im = plt.imshow(
        q_values,
        aspect="auto",
        cmap="YlGnBu"
    )

    plt.colorbar(im, label="Q-Value")

    plt.xticks(
        range(len(pivot.columns)),
        pivot.columns,
        rotation=45,
        fontsize=11
    )

    plt.yticks(
        range(len(pivot.index)),
        pivot.index,
        fontsize=11
    )

    threshold = np.mean(q_values)

    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):

            value = q_values[i, j]

            text_color = "white" if value < threshold else "black"

            plt.text(
                j,
                i,
                f"{value:.1f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=11,
                fontweight="bold"
            )

    #plt.title(
       # "Heatmap des Q-values",
        #fontsize=14,
        #fontweight="bold"
    #)

    output_file = output_dir / "q_values_heatmap.png"

    plt.xlabel("Actions", fontsize=12, fontweight="bold")
    plt.ylabel("États", fontsize=12, fontweight="bold")
    plt.grid(False)
    plt.tight_layout()
    plt.savefig(output_file, dpi=300)

    print(f"Heatmap Q-values exportée vers : {output_file}")

    plt.close()

def plot_optimal_trajectory(trajectory_df):

    import matplotlib.pyplot as plt
    from pathlib import Path

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    state_to_number = {
        "Crise":0,
        "Transition":1,
        "Stabilite":2,
        "Expansion":3
    }

    y = [
        state_to_number[s]
        for s in trajectory_df["State"]
    ]

    # année de départ
    start_year = 2026

    years = list(
        range(
            start_year,
            start_year + len(trajectory_df)
        )
    )

    plt.figure(
        figsize=(10,5)
    )

    plt.plot(
        years,
        y,
        marker="o",
        linewidth=2
    )

    plt.yticks(
        [0,1,2,3],
        [
            "Crise",
            "Transition",
            "Stabilite",
            "Expansion"
        ]
    )

    # affichage optionnel des actions
    for i, action in enumerate(
        trajectory_df["Action"]
    ):

        plt.text(
            years[i],
            y[i]+0.08,
            action,
            fontsize=8,
            ha="center"
        )

    plt.xlabel(
        "Année"
    )
    plt.yticks(
        [0,1,2],
        [
            "Reprise",
            "Stress",
            "Expansion"
        ]
    )

    plt.ylabel(
        "Régime macroéconomique"
    )
    
    plt.grid(
        True,
        alpha=0.3
    )

    output_file = (
        output_dir /
        "optimal_policy_trajectory.png"
    )

    plt.tight_layout()

    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    print(
        f"Graphique trajectoire exporté : {output_file}"
    )

    plt.close()
def plot_optimal_policy(states, values, policy):

    import matplotlib.pyplot as plt
    from pathlib import Path

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(states, values)

    for i, bar in enumerate(bars):

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            policy[i],
            ha='center',
            va='bottom',
            fontsize=10
        )

   # ax.set_title("Valeur optimale et politique optimale")
    ax.set_ylabel("Valeur Bellman")

    output_file = output_dir / "optimal_policy.png"

    plt.tight_layout()
    plt.savefig(output_file, dpi=300)

    print(f"Graphique Bellman exporté vers : {output_file}")

    plt.close()

def plot_cumulative_rewards_distribution(cumulative_rewards):

    import matplotlib.pyplot as plt
    from pathlib import Path

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    plt.figure(figsize=(8, 4))

    plt.hist(cumulative_rewards, bins=30)

    plt.xlabel("Gain cumulé")
    plt.ylabel("Fréquence")

    #plt.title("Distribution des gains cumulés")

    plt.grid(True, alpha=0.3)

    output_file = output_dir / "cumulative_rewards_distribution.png"

    plt.tight_layout()
    plt.savefig(output_file, dpi=300)

    print(f"Histogramme des gains exporté vers : {output_file}")

    plt.close()

def plot_risk_return_frontier(comparison_df):

    import matplotlib.pyplot as plt
    from pathlib import Path

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    plt.figure(figsize=(9, 6))
    xmin = comparison_df["Std_Reward"].min()
    xmax = comparison_df["Std_Reward"].max()

    margin = (xmax - xmin) * 0.30

    xmin_plot = xmin - margin
    xmax_plot = xmax + margin

    plt.axvspan(xmin_plot, xmin_plot + (xmax_plot-xmin_plot)/3, alpha=0.10)
    plt.axvspan(xmin_plot + (xmax_plot-xmin_plot)/3, xmin_plot + 2*(xmax_plot-xmin_plot)/3, alpha=0.10)
    plt.axvspan(xmin_plot + 2*(xmax_plot-xmin_plot)/3, xmax_plot, alpha=0.10)

    plt.xlim(xmin_plot, xmax_plot)
    x = comparison_df["Std_Reward"]
    y = comparison_df["Gain_Moyen"]

    colors = comparison_df["Temps_Crise"]
    sizes = comparison_df["VaR_95"] - comparison_df["VaR_5"]

    scatter = plt.scatter(
        x,
        y,
        c=colors,
        s=sizes * 3,
        alpha=0.75
    )

    plt.colorbar(scatter, label="Temps passé en Crise")

    for _, row in comparison_df.iterrows():

        policy_label = (
            f"γ={row['Gamma']:.3f}\n"
            f"{row['Policy_Crise']}/"
            f"{row['Policy_Transition']}/"
            f"{row['Policy_Stabilite']}/"
            f"{row['Policy_Expansion']}"
        )

        plt.text(
            row["Std_Reward"],
            row["Gain_Moyen"],
            policy_label,
            fontsize=8
        )

    plt.xlabel("Risque (écart-type des gains)")
    plt.ylabel("Gain moyen")
    #plt.title("Frontière risque / rendement des politiques")

    plt.grid(True, alpha=0.3)

    output_file = output_dir / "risk_return_frontier_enriched.png"
    plt.axvspan(
        58,
        68,
        alpha=0.08,
        color="green"
    )

    plt.text(
        59,
        696,
        "Zone prudente",
        fontsize=10
    )

    plt.axvspan(
        68,
        80,
        alpha=0.08,
        color="orange"
    )

    plt.text(
        71,
        696,
        "Zone équilibrée",
        fontsize=10
    )

    plt.axvspan(
        80,
        90,
        alpha=0.08,
        color="red"
    )

    plt.text(
        84,
        689,
        "Zone agressive\n(risque élevé)",
        fontsize=10,
        fontweight="bold",
        bbox=dict(boxstyle="round", alpha=0.15)
    )
    plt.subplots_adjust(
    left=0.15,
    right=0.95,
    top=0.88,
    bottom=0.32
)
    plt.savefig(output_file, dpi=300)

    print(f"Frontière enrichie exportée vers : {output_file}")

    plt.close()
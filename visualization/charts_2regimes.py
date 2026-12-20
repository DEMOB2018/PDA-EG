import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np

# =========================
# LABELS DES 2 RÉGIMES HMM
# =========================

REGIME_LABELS = {
    "Expansion_macro": "Expansion macroéconomique",
    "Stabilisation_Post_Choc": "Stabilisation / post-choc"
}

ACTION_LABELS = {
    "Austerity": 0,
    "Stimulus": 1,
    "Investment": 2,
    "Status_Quo": 3
}

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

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


def plot_gamma_policy_sensitivity(gammas, states, policies):

    import matplotlib.pyplot as plt
    from pathlib import Path

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    offsets = {
        "Expansion_macro": -0.03,
        "Stabilisation_Post_Choc": 0.03
    }

    action_to_number = ACTION_LABELS
   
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
            label=REGIME_LABELS[state]
        )

    plt.yticks(
        [0, 1, 2, 3],
        ["Austerity", "Stimulus", "Investment", "Status Quo"]
    )

    plt.xlabel("Gamma")
    plt.ylabel("Action optimale")
    plt.grid(True, alpha=0.3)
    plt.legend()

    output_file = output_dir / "gamma_policy_sensitivity_2regimes.png"

    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()

    print(f"Graphique sensibilité gamma 2regimes exporté vers : {output_file}")

    plt.close()

def plot_q_heatmap(q_df):

    import matplotlib.pyplot as plt
    import numpy as np
    from pathlib import Path

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    # Libellés des états
    state_labels = {
        "Expansion_macro": "Expansion macroéconomique",
        "Stabilisation_Post_Choc": "Stabilisation / post-choc"
    }

    # Libellés des actions
    action_labels = {
        "Austerity": "Austerity",
        "Stimulus": "Stimulus",
        "Investment": "Investment",
        "Status_Quo": "Status Quo"
    }

    q_df = q_df.copy()

    q_df["State"] = q_df["State"].map(state_labels)
    q_df["Action"] = q_df["Action"].map(action_labels)

    pivot = q_df.pivot(
        index="State",
        columns="Action",
        values="Q_Value"
    )

    pivot = pivot[
        ["Austerity", "Stimulus", "Investment", "Status Quo"]
    ]

    q_values = pivot.values

    plt.figure(figsize=(11, 5))

    im = plt.imshow(
        q_values,
        aspect="auto",
        cmap="YlGnBu"
    )

    plt.colorbar(im, label="Q-Value")

    plt.xticks(
        range(len(pivot.columns)),
        pivot.columns,
        rotation=30,
        fontsize=11
    )

    plt.yticks(
        range(len(pivot.index)),
        pivot.index,
        fontsize=11
    )

    plt.title(
        "Q-values obtenues par l'algorithme de Q-Learning",
        fontsize=13,
        fontweight="bold"
    )
    threshold = np.mean(q_values)

    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):

            value = q_values[i, j]

            text_color = "white" if value < threshold else "black"

            plt.text(
                j,
                i,
                f"{value:.2f}",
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

    output_file = output_dir / "q_values_heatmap_2regimes.png"

    plt.xlabel("Actions", fontsize=12, fontweight="bold")
    plt.ylabel("États", fontsize=12, fontweight="bold")
    plt.grid(False)
    plt.tight_layout()
    plt.savefig(output_file, dpi=300)

    print(f"Heatmap Q-values 2regimes exportée vers : {output_file}")

    plt.close()

def plot_optimal_trajectory(trajectory_df):

    import matplotlib.pyplot as plt
    from pathlib import Path

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    state_to_number = {
        "Expansion macro": 0,
        "Stabilisation_Post_Choc": 1
    }

    y = [
        state_to_number[s]
        for s in trajectory_df["State"]
    ]

    start_year = 2026

    years = list(
        range(
            start_year,
            start_year + len(trajectory_df)
        )
    )

    plt.figure(figsize=(10, 5))

    plt.plot(
        years,
        y,
        marker="o",
        linewidth=2
    )

    plt.yticks(
        [0, 1],
        [
            "Expansion macroéconomique",
            "Stabilisation / post-choc"
        ]
    )

    for i, action in enumerate(trajectory_df["Action"]):

        plt.text(
            years[i],
            y[i] + 0.05,
            action,
            fontsize=8,
            ha="center"
        )

    plt.xlabel("Année")
    plt.ylabel("Régime macroéconomique")
    plt.ylim(-0.2, 1.2)
    plt.grid(True, alpha=0.3)

    output_file = output_dir / "optimal_policy_trajectory_2regimes.png"

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Graphique trajectoire 2regimes exporté : {output_file}")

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

    output_file = output_dir / "optimal_Bellman_policy.png"

    plt.tight_layout()
    plt.savefig(output_file, dpi=300)

    print(f"Graphique Optimal Bellman exporté vers : {output_file}")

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

    output_file = output_dir / "cumulative_rewards_distribution_2R.png"

    plt.tight_layout()
    plt.savefig(output_file, dpi=300)

    print(f"Histogramme des gains2R exporté vers : {output_file}")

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

    colors = comparison_df["Temps_Stabilisation"]

    sizes = comparison_df["VaR_95"] - comparison_df["VaR_5"]

    scatter = plt.scatter(
        x,
        y,
        c=colors,
        s=sizes * 3,
        alpha=0.75
    )

    plt.colorbar(
        scatter,
        label="Temps passé en stabilisation / post-choc"
    )

    
    for _, row in comparison_df.iterrows():

        policy_label = f"γ={row['Gamma']:.3f}"

        gamma = round(row["Gamma"], 3)

    if gamma <= 0.90:
        dx, dy = 0.2, 0.5

    elif gamma <= 0.95:
        dx, dy = 0.2, 0.5

    else:
         dx, dy = 1.2, -1.2

    plt.text(
        row["Std_Reward"] + dx,
        row["Gain_Moyen"] + dy,
        policy_label,
        fontsize=9,
        fontweight="bold"
    )
    plt.xlabel("Risque (écart-type des gains)")
    plt.ylabel("Gain moyen")
    #plt.title("Frontière risque / rendement des politiques")

    plt.grid(True, alpha=0.3)

    output_file = output_dir / "risk_return_frontier_enriched_2R.png"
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
        73,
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
        86,
        696,
        "Zone agressive",
        fontsize=10,
        ha="center"
    )
    plt.savefig(output_file, dpi=300)

    print(f"Frontière enrichie 2R exportée vers : {output_file}")

    plt.close()

if __name__ == "__main__":

    import pandas as pd

    # =========================
    # TEST FRONTIÈRE RISQUE-RENDEMENT
    # =========================

    comparison_df = pd.DataFrame({
        "Gamma": [0.90, 0.95, 0.99],
        "Std_Reward": [58, 72, 84],
        "Gain_Moyen": [650, 670, 690],
        "Temps_Stabilisation": [0.32, 0.28, 0.25],
        "VaR_5": [600, 620, 640],
        "VaR_95": [700, 720, 740],
        "Policy_Expansion": ["Investment", "Investment", "Investment"],
        "Policy_Stabilisation": ["Investment", "Investment", "Investment"]
    })

    plot_risk_return_frontier(comparison_df)

    # =========================
    # TEST HEATMAP Q-VALUES 2 RÉGIMES
    # =========================

    q_df = pd.DataFrame([
        {"State": "Expansion_macro", "Action": "Austerity", "Q_Value": 7.3443},
        {"State": "Expansion_macro", "Action": "Stimulus", "Q_Value": 7.3804},
        {"State": "Expansion_macro", "Action": "Investment", "Q_Value": 7.4365},
        {"State": "Expansion_macro", "Action": "Status_Quo", "Q_Value": 7.3940},

        {"State": "Stabilisation_Post_Choc", "Action": "Austerity", "Q_Value": 7.1711},
        {"State": "Stabilisation_Post_Choc", "Action": "Stimulus", "Q_Value": 7.1513},
        {"State": "Stabilisation_Post_Choc", "Action": "Investment", "Q_Value": 7.2215},
        {"State": "Stabilisation_Post_Choc", "Action": "Status_Quo", "Q_Value": 7.1431},
    ])

    plot_q_heatmap(q_df)
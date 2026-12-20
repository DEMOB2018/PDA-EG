import pandas as pd
import numpy as np


def classify_state(row):

    growth = row["GDP_Growth"]
    inflation = row["Inflation"]
    deficit = row["Budget_Deficit"]
    reserves = row["FX_Reserves"]
    debt = row["Debt_GDP"]
    oil = row["Oil_Price"]

    # =====================
    # CRISE
    # =====================
    if (
        growth < 2
        and (
            inflation > 6
            or deficit > 8
            or reserves < 70
        )
    ):
        return "Crise"

    # =====================
    # EXPANSION
    # =====================
    elif (
        growth > 4
        and inflation < 5
        and oil > 70
    ):
        return "Expansion"

    # =====================
    # STABILITE
    # =====================
    elif (
        growth >= 2
        and inflation < 6
        and deficit < 8
    ):
        return "Stabilite"

    # =====================
    # TRANSITION
    # =====================
    else:
        return "Transition"
def estimate_transition_matrix(df, state_column="State_Auto"):

    states = sorted(df[state_column].unique())
    n = len(states)

    counts = np.zeros((n, n))

    for i in range(len(df) - 1):

        s1 = df.iloc[i][state_column]
        s2 = df.iloc[i + 1][state_column]

        row = states.index(s1)
        col = states.index(s2)

        counts[row, col] += 1

    P = np.zeros_like(counts)

    for i in range(n):

        row_sum = counts[i].sum()

        if row_sum > 0:
            P[i] = counts[i] / row_sum

    return states, counts, P
    


def plot_empirical_transition_matrix(states, P):

    import matplotlib.pyplot as plt
    from pathlib import Path

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    plt.figure(figsize=(7, 5))

    plt.imshow(P, cmap="YlGnBu", aspect="auto")
    plt.colorbar(label="Probabilité de transition")

    plt.xticks(range(len(states)), states, rotation=45)
    plt.yticks(range(len(states)), states)

    for i in range(len(states)):
        for j in range(len(states)):

            value = P[i, j]

            text_color = "white" if value > 0.6 else "black"

            plt.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontweight="bold",
                color=text_color
            )

    plt.title("Matrice de transition empirique")
    plt.xlabel("État futur")
    plt.ylabel("État courant")

    output_file = output_dir / "empirical_transition_matrix.png"

    plt.tight_layout()
    plt.savefig(output_file, dpi=300)

    print(f"\nHeatmap exportée vers : {output_file}")

    plt.close


def plot_states_timeline(df):

    import matplotlib.pyplot as plt
    from pathlib import Path

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    state_to_number = {
        "Crise": 0,
        "Transition": 1,
        "Stabilite": 2,
        "Expansion": 3
    }

    y = [
        state_to_number[s]
        for s in df["State_Auto"]
    ]

    plt.figure(figsize=(10, 4))

    plt.plot(
        df["Year"],
        y,
        marker="o",
        linewidth=2
    )

    plt.yticks(
        [0, 1, 2, 3],
        ["Crise", "Transition", "Stabilite", "Expansion"]
    )

    plt.xlabel("Année")
    plt.ylabel("Régime économique")
    plt.title("Évolution des régimes macroéconomiques")
    plt.grid(True)

    output_file = output_dir / "states_timeline.png"

    plt.tight_layout()
    plt.savefig(output_file, dpi=300)

    print(f"\nTimeline exportée vers : {output_file}")

    plt.show()

def compute_stationary_distribution(P, n_iter=1000):

    n = P.shape[0]

    pi = np.ones(n) / n

    for _ in range(n_iter):
        pi = pi @ P

    return pi

if __name__ == "__main__":

    df = pd.read_excel(
        "data/macroeconomic/algeria_macro_data.xlsx",
        sheet_name="Macro_Data"
    )

    df["State_Auto"] = df.apply(
        classify_state,
        axis=1
    )

    print("\nDonnées avec états automatiques :")
    print(df[[
        "Year",
        "GDP_Growth",
        "Inflation",
        "Budget_Deficit",
        "FX_Reserves",
        "State_Auto"
    ]])

    states, counts, P = estimate_transition_matrix(
        df,
        state_column="State_Auto"
    )

    print("\nÉtats :")
    print(states)

    print("\nComptages :")
    print(counts)

    print("\nMatrice de transition estimée :")
    print(P)

    print("\nSomme des lignes :")
    print(P.sum(axis=1))

    
    pi = compute_stationary_distribution(P)

    print("\nDistribution stationnaire empirique :")
    for state, value in zip(states, pi):
        print(f"{state} : {value:.2%}")

    # =========================
    # SAUVEGARDE EXCEL
    # =========================

    df["State"] = df["State_Auto"]

    df.to_excel(
        "data/macroeconomic/algeria_macro_data.xlsx",
        sheet_name="Macro_Data",
        index=False
    )

    print("\nFichier Excel mis à jour avec les états.")

    plot_empirical_transition_matrix(states, P)
    plot_states_timeline(df)
    # =========================
    # EXPORT RÉSULTATS MARKOV
    # =========================

    output_file = "outputs/empirical_markov_results.xlsx"

    P_df = pd.DataFrame(
        P,
        index=states,
        columns=states
    )

    pi_df = pd.DataFrame({
        "State": states,
        "Stationary_Probability": pi
    })

    counts_df = pd.DataFrame(
        counts,
        index=states,
        columns=states
    )

    with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Macro_Data_With_States", index=False)
        counts_df.to_excel(writer, sheet_name="Transition_Counts")
        P_df.to_excel(writer, sheet_name="Transition_Matrix")
        pi_df.to_excel(writer, sheet_name="Stationary_Distribution", index=False)

    print(f"\nRésultats Markov exportés vers : {output_file}")

import pandas as pd
import matplotlib.pyplot as plt


def plot_bellman_vs_qlearning(bellman_policy, learned_policy):

    df = pd.DataFrame({
        "State": bellman_policy.keys(),
        "Bellman": bellman_policy.values()
    })

    df = df.merge(
        learned_policy[["State", "Best_Action"]],
        on="State",
        how="left"
    )

    df = df.rename(columns={"Best_Action": "Q_Learning"})

    print("\nComparaison Bellman vs Q-Learning :")
    print(df)

    df.to_excel(
        "outputs/bellman_vs_qlearning.xlsx",
        index=False
    )

    plt.figure(figsize=(10, 5))

    x = range(len(df))

    plt.scatter(x, df["Bellman"], label="Bellman", s=120)
    plt.scatter(x, df["Q_Learning"], label="Q-Learning", s=120)

    plt.xticks(x, df["State"])

    #plt.title("Comparaison des politiques : Bellman vs Q-Learning")
    plt.xlabel("États macroéconomiques")
    plt.ylabel("Action optimale")

    plt.legend()
    plt.grid(True)

    plt.savefig(
        "outputs/bellman_vs_qlearning.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Comparaison Bellman vs Q-Learning exportée.")
import pandas as pd
import matplotlib.pyplot as plt


def plot_bellman_vs_qlearning_heatmap(bellman_policy, learned_policy):

    df = pd.DataFrame({
        "State": bellman_policy.keys(),
        "Bellman": bellman_policy.values()
    })

    df = df.merge(
        learned_policy[["State", "Best_Action"]],
        on="State",
        how="left"
    )

    df = df.rename(columns={"Best_Action": "Q-Learning"})

    action_codes = {
        "Austerity": 0,
        "Stimulus": 1,
        "Save": 2,
        "Invest": 3
    }

    heatmap_data = df[["Bellman", "Q-Learning"]].apply(
    lambda col: col.map(action_codes)
).astype(float)
    plt.figure(figsize=(8, 5))

    plt.imshow(heatmap_data, aspect="auto")

    plt.xticks(range(2), ["Bellman", "Q-Learning"])
    plt.yticks(range(len(df)), df["State"])

    #plt.title("Heatmap des politiques : Bellman vs Q-Learning")

    for i in range(len(df)):
        for j in range(2):
            action = df.iloc[i, j + 1]
            plt.text(j, i, action, ha="center", va="center")

    plt.colorbar(label="Code action")

    plt.savefig(
        "outputs/bellman_vs_qlearning_heatmap.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Heatmap Bellman vs Q-Learning exportée.")
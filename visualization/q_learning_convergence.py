import matplotlib.pyplot as plt
import pandas as pd


def plot_q_learning_convergence(rewards_history):

    plt.figure(figsize=(10,6))

    # Moyenne glissante
    window = 100

    moving_avg = (
        pd.Series(rewards_history)
        .rolling(window)
        .mean()
    )

    # Courbe brute (optionnelle)
    plt.plot(rewards_history, alpha=0.3)

    # Courbe lissée
    plt.plot(
        moving_avg,
        linewidth=3
    )

    #plt.title("Convergence du Q-Learning")

    plt.xlabel("Épisodes")

    plt.ylabel("Récompense cumulée")

    plt.grid(True)

    plt.savefig(
        "outputs/q_learning_convergence.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Graphique convergence Q-Learning exporté.")
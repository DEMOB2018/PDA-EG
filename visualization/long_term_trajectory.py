import matplotlib.pyplot as plt
import pandas as pd


def plot_long_term_trajectory(trajectory):

    df = pd.DataFrame(trajectory)

    variables = [
        "growth",
        "deficit",
        "reserves",
        "inflation",
        "reward"
    ]

    for var in variables:

        plt.figure(figsize=(10,5))

        plt.plot(
            df["t"],
            df[var],
            marker="o"
        )

        #plt.title(
         #   f"Évolution de {var}"
        #)

        plt.xlabel("Période")

        plt.ylabel(var)

        plt.grid(True)

        plt.savefig(
            f"outputs/{var}_trajectory.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

    print("Trajectoires long terme exportées.")
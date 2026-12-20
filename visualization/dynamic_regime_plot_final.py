import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd


def plot_dynamic_regimes(df_dynamic_regimes):

    output_dir = Path(r"D:\Budget MDP\outputs")
    output_dir.mkdir(exist_ok=True)

    df_dynamic_regimes = df_dynamic_regimes.copy()

    df_dynamic_regimes = df_dynamic_regimes[
        df_dynamic_regimes["Dynamic_Regime"].isin([0, 1])
    ]

    plt.figure(figsize=(14, 6))

    scatter = plt.scatter(
        df_dynamic_regimes["Year"],
        df_dynamic_regimes["Window_Start"],
        c=df_dynamic_regimes["Dynamic_Regime"],
        s=80,
        vmin=0,
        vmax=1
    )

    cbar = plt.colorbar(scatter)
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels([
        "0 : Expansion macroéconomique",
        "1 : Stabilisation / post-choc"
    ])
    cbar.set_label("Régime HMM retenu")

    plt.xlabel("Année")
    plt.ylabel("Début de fenêtre")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output_dir / "dynamic_regimes_plot.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Graphique des régimes dynamiques à 2 régimes exporté.")


if __name__ == "__main__":

    df = pd.read_excel(
        r"D:\Budget MDP\outputs\hmm_regimes_interpretes.xlsx"
    )

    df_dynamic = df[["Year", "HMM_Regime"]].copy()

    df_dynamic["Window_Start"] = df_dynamic["Year"]

    df_dynamic = df_dynamic.rename(
        columns={
            "HMM_Regime": "Dynamic_Regime"
        }
    )

    plot_dynamic_regimes(df_dynamic)
    print(df[["Year", "HMM_Regime"]])
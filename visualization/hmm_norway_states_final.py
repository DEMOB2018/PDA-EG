import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

df = pd.read_excel(
    r"D:\Budget MDP\outputs\hmm_norway_final.xlsx"
)

plt.figure(figsize=(12,5))

plt.plot(
    df["Year"],
    df["HMM_Regime"],
    marker="o"
)

plt.yticks(
    [0,1],
    [
        "0 : Stabilité structurelle",
        "1 : Régime post-choc / inflation élevée"
    ]
)

plt.xlabel("Année")
plt.ylabel("Régime HMM")

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    r"D:\Budget MDP\thesis\figures\hmm_norway_states_final_2regimes.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Graphique Norvège exporté.")
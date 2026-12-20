import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


INPUT_FILE = Path(r"D:\Budget MDP\outputs\hmm_saudi_final.xlsx")
OUTPUT_FILE = Path(r"D:\Budget MDP\thesis\figures\hmm_saudi_states_final_2regimes.png")

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

df = pd.read_excel(INPUT_FILE)

plt.figure(figsize=(12, 5))

plt.plot(
    df["Year"],
    df["HMM_Regime"],
    marker="o",
    linewidth=2
)

plt.yticks(
    [0, 1],
    [
        "0 : Expansion macroéconomique",
        "1 : Consolidation macroéconomique"
    ]
)

plt.xlabel("Année")
plt.ylabel("Régime HMM")
plt.ylim(-0.2, 1.2)
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_FILE,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Graphique Arabie saoudite exporté :")
print(OUTPUT_FILE)
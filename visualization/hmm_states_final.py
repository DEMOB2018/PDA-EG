import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


OUTPUT_DIR = Path(r"D:\Budget MDP\outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


df = pd.read_excel(
    r"D:\Budget MDP\outputs\hmm_regimes_interpretes.xlsx"
)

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
        "1 : Stabilisation / post-choc"
    ]
)

plt.xlabel("Année")
plt.ylabel("Régime HMM")
plt.ylim(-0.2, 1.2)
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "hmm_states.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("hmm_states.png généré en version finale à 2 régimes.")
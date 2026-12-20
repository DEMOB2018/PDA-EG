import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd

output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

df = pd.DataFrame({
    "Régime": [
        "Stabilisation / post-choc",
        "Expansion macroéconomique"
    ],
    "Austerity": [77.95, 22.05],
    "Investment": [27.92, 72.08]
})

ax = df.plot(
    x="Régime",
    y=["Austerity", "Investment"],
    kind="bar",
    figsize=(9, 6)
)

ax.set_ylabel("Probabilité des régimes (%)")
ax.set_xlabel("Régime macroéconomique")
ax.set_ylim(0, 100)

plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.3)
plt.legend(title="Politique économique ")
plt.tight_layout()
plt.title(
    "Impact des politiques publiques sur les régimes macroéconomiques à l'horizon 2040",
    fontsize=13,
    fontweight="bold"
)

for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.1f%%",
        fontsize=10,
        padding=3
    )


output_file = output_dir / "monte_carlo_policy_2040.png"
plt.savefig(output_file, dpi=300, bbox_inches="tight")
plt.close()

print(f"Figure exportée : {output_file}")
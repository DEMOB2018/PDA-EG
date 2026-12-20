import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

steps = [
    ("Données macroéconomiques\n(FMI, Banque mondiale)",
     "Observation des variables économiques"),

    ("Modèles HMM",
     "Détection des régimes macroéconomiques"),

    ("Chaînes de Markov",
     "Estimation des probabilités de transition"),

    ("Processus de Décision Markovien\n(MDP)",
     "Optimisation analytique des politiques publiques"),

    ("Q-Learning",
     "Apprentissage adaptatif des décisions"),

    ("Simulations Monte Carlo",
     "Évaluation prospective à long terme"),

    ("Décision publique optimale",
     "Recommandation de politiques économiques"),

    ("Gouvernance économique intelligente",

     "Plateforme d'aide à la décision pour la gouvernance économique")
]

fig, ax = plt.subplots(figsize=(10, 15))

ax.set_xlim(0, 10)
ax.set_ylim(0, 17)
ax.axis("off")

box_width = 7.6
box_height = 1.10
x_center = 5
x_left = x_center - box_width / 2

y_start = 14.7
y_gap = 1.65

ax.text(
    5,
    16.4,
    "Architecture décisionnelle probabiliste intégrée",
    ha="center",
    va="center",
    fontsize=18,
    fontweight="bold"
)

ax.text(
    5,
    15.9,
    "De la détection des régimes à la décision publique optimale",
    ha="center",
    va="center",
    fontsize=12
)

for i, (title, subtitle) in enumerate(steps):

    y = y_start - i * y_gap

   # Dernière boîte en vert clair
    if i == len(steps) - 1:
        box_color = "#d8f3dc"
    else:
        box_color = "#eef4ff" 

    box = FancyBboxPatch(
        (x_left, y - box_height / 2),
        box_width,
        box_height,
        boxstyle="round,pad=0.04,rounding_size=0.10",
        linewidth=1.4,
        edgecolor="black",
        facecolor=box_color
    )

    ax.add_patch(box)

    ax.text(
        x_center,
        y + 0.18,
        title,
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold"
    )

    ax.text(
        x_center,
        y - 0.22,
        subtitle,
        ha="center",
        va="center",
        fontsize=10
    )

    if i < len(steps) - 1:

        y_next = y_start - (i + 1) * y_gap

        arrow = FancyArrowPatch(
            (x_center, y - box_height / 2),
            (x_center, y_next + box_height / 2),
            arrowstyle="-|>",
            mutation_scale=22,
            linewidth=2.2,
            color="black"
        )

        ax.add_patch(arrow)

output_file = output_dir / "architecture_decisionnelle_finale.png"

plt.savefig(
    output_file,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(f"Figure exportée : {output_file}")
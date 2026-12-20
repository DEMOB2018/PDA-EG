import pandas as pd

comparison = pd.DataFrame({

    "Method": [

        "Bellman_Normatif",
        "QLearning_Normatif",
        "QLearning_Empirique"

    ],

    "Stress_macro": [

        "Austerity",
        "Austerity",
        "Investment"

    ],

    "Expansion_macro": [

        "Investment",
        "Investment",
        "Investment"

    ]
})

print("\nComparaison des politiques optimales :\n")
print(comparison)

comparison.to_excel(
    "outputs/policy_comparison.xlsx",
    index=False
)

print(
    "\nExport termine : outputs/policy_comparison.xlsx"
)
import numpy as np
import pandas as pd

P = np.array([
    [0.857143, 0.0,      0.0,      0.142857],
    [0.0,      0.888889, 0.111111, 0.0],
    [0.111111, 0.0,      0.888889, 0.0],
    [0.15,      0.0,      0.20,      0.65]
])

regime_names = {
    0: "Stress_budgetaire",
    1: "Consolidation_macro",
    2: "Expansion_petroliere",
    3: "Reprise_reequilibrage"
}

n_sim = 10000
horizon = 10

results = []

for _ in range(n_sim):

    state = 3      # régime actuel (2023)

    path = [state]

    for t in range(horizon):

        state = np.random.choice(
            [0,1,2,3],
            p=P[state]
        )

        path.append(state)

    results.append(path)

results = pd.DataFrame(results)

print(results.head())

final_states = results[horizon]

distribution = final_states.value_counts(normalize=True).sort_index()

print("\nDistribution des regimes apres", horizon, "ans :")
print(distribution)

distribution.to_excel("outputs/monte_carlo_regime_distribution.xlsx")
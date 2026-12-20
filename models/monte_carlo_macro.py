import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


states = [
    "Crise",
    "Transition",
    "Stabilite",
    "Reprise"
]


transition_matrices = {
    "Austerity": np.array([
        [0.40, 0.40, 0.20, 0.00],
        [0.20, 0.50, 0.25, 0.05],
        [0.05, 0.25, 0.65, 0.05],
        [0.05, 0.30, 0.50, 0.15],
    ]),

    "Stimulus": np.array([
        [0.30, 0.35, 0.25, 0.10],
        [0.10, 0.35, 0.40, 0.15],
        [0.05, 0.20, 0.55, 0.20],
        [0.05, 0.15, 0.35, 0.45],
    ]),

    "Investment": np.array([
        [0.15, 0.25, 0.35, 0.25],
        [0.05, 0.25, 0.45, 0.25],
        [0.02, 0.15, 0.55, 0.28],
        [0.01, 0.10, 0.30, 0.59],
    ]),

    "Status_Quo": np.array([
        [0.50, 0.30, 0.15, 0.05],
        [0.15, 0.50, 0.30, 0.05],
        [0.05, 0.20, 0.65, 0.10],
        [0.05, 0.20, 0.40, 0.35],
    ])
}


def simulate_policy(P, states, initial_state, horizon, n_simulations, seed=42):

    np.random.seed(seed)

    state_to_index = {s: i for i, s in enumerate(states)}
    initial_index = state_to_index[initial_state]

    all_paths = []

    for _ in range(n_simulations):

        current_state = initial_index
        path = [current_state]

        for _ in range(horizon):

            next_state = np.random.choice(
                range(len(states)),
                p=P[current_state]
            )

            path.append(next_state)
            current_state = next_state

        all_paths.append(path)

    all_paths = np.array(all_paths)

    distributions = []

    for t in range(horizon + 1):

        counts = np.bincount(
            all_paths[:, t],
            minlength=len(states)
        )

        distributions.append(counts / n_simulations)

    distributions = np.array(distributions)

    final_distribution = {
        state: distributions[-1, i]
        for i, state in enumerate(states)
    }

    return all_paths, distributions, final_distribution


output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

n_simulations = 50000
horizon = 20
initial_state = "Crise"


comparison_rows = []

for policy_name, P in transition_matrices.items():

    all_paths, distributions, final_distribution = simulate_policy(
        P=P,
        states=states,
        initial_state=initial_state,
        horizon=horizon,
        n_simulations=n_simulations,
        seed=42
    )

    row = {"Policy": policy_name}
    row.update(final_distribution)
    comparison_rows.append(row)

    plt.figure(figsize=(12, 6))

    for i, state in enumerate(states):
        plt.plot(
            range(horizon + 1),
            distributions[:, i],
            label=state,
            linewidth=2
        )

    plt.xlabel("Temps")
    plt.ylabel("Probabilité")
    plt.title(f"Monte Carlo des régimes - Politique {policy_name}")
    plt.legend()
    plt.grid(True)

    output_png = output_dir / f"monte_carlo_{policy_name}.png"

    plt.tight_layout()
    plt.savefig(output_png, dpi=300)
    plt.close()

    print(f"Graphique exporté : {output_png}")


comparison_df = pd.DataFrame(comparison_rows)

print("\nComparaison Monte Carlo des politiques :")
print(comparison_df)

output_excel = output_dir / "monte_carlo_policy_comparison.xlsx"
comparison_df.to_excel(output_excel, index=False)

print(f"\nComparaison exportée vers : {output_excel}")
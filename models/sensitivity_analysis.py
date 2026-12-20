import numpy as np
import pandas as pd


states = [
    "Stress_budgetaire",
    "Consolidation_macro",
    "Expansion_petroliere",
    "Reprise_reequilibrage"
]

actions = [
    "Austerity",
    "Stimulus",
    "Investment",
    "Status_Quo"
]

P = np.array([
    [0.857143, 0.0,      0.0,      0.142857],
    [0.0,      0.888889, 0.111111, 0.0],
    [0.111111, 0.0,      0.888889, 0.0],
    [0.20,     0.0,      0.20,     0.60]
])

base_reward = {
    0: 0.193056,
    1: 0.224000,
    2: 0.422854,
    3: 0.304307
}

policy_effect = {
    0: {"Austerity": 0.10, "Stimulus": -0.08, "Investment": -0.03, "Status_Quo": -0.05},
    1: {"Austerity": 0.01, "Stimulus": 0.03, "Investment": 0.08, "Status_Quo": 0.00},
    2: {"Austerity": -0.02, "Stimulus": 0.04, "Investment": 0.10, "Status_Quo": 0.03},
    3: {"Austerity": -0.03, "Stimulus": 0.06, "Investment": 0.08, "Status_Quo": 0.02}
}


def build_rewards():
    rewards = {}
    for s in range(len(states)):
        rewards[s] = {}
        for a in actions:
            rewards[s][a] = base_reward[s] + policy_effect[s][a]
    return rewards


def value_iteration(P, rewards, gamma, max_iter=1000, tol=1e-6):
    n_states = len(states)
    V = np.zeros(n_states)

    for _ in range(max_iter):
        V_old = V.copy()

        for s in range(n_states):
            values = []

            for a in actions:
                expected_future = np.sum(P[s] * V_old)
                values.append(rewards[s][a] + gamma * expected_future)

            V[s] = max(values)

        if np.max(np.abs(V - V_old)) < tol:
            break

    policy = {}

    for s in range(n_states):
        best_action = None
        best_value = -1e9

        for a in actions:
            expected_future = np.sum(P[s] * V)
            value = rewards[s][a] + gamma * expected_future

            if value > best_value:
                best_value = value
                best_action = a

        policy[states[s]] = best_action

    return V, policy


rewards = build_rewards()

gamma_values = [
    0.70,
    0.80,
    0.90,
    0.95,
    0.99
]

results = []

for gamma in gamma_values:
    V, policy = value_iteration(P, rewards, gamma)

    for i, state in enumerate(states):
        results.append({
            "Gamma": gamma,
            "Regime": state,
            "Valeur_Optimale": V[i],
            "Politique_Optimale": policy[state]
        })

df = pd.DataFrame(results)

print("\nAnalyse de sensibilite au facteur gamma :")
print(df)

df.to_excel(
    "outputs/sensitivity_gamma.xlsx",
    index=False
)

print("\nExport termine : outputs/sensitivity_gamma.xlsx")
import numpy as np
import pandas as pd


# =====================================================
# ETATS = REGIMES HMM
# =====================================================

states = [
    "Stress_budgetaire",
    "Consolidation_macro",
    "Expansion_petroliere",
    "Reprise_reequilibrage"
]


# =====================================================
# ACTIONS
# =====================================================

actions = [
    "Austerity",
    "Stimulus",
    "Investment",
    "Status_Quo"
]


# =====================================================
# MATRICE HMM
# =====================================================

P = np.array([

    [0.857143, 0.0,      0.0,      0.142857],

    [0.0,      0.888889, 0.111111, 0.0],

    [0.111111, 0.0,      0.888889, 0.0],

    [0.15,     0.0,      0.20,     0.65]

])


# =====================================================
# RECOMPENSES
# =====================================================

# =====================================================
# RECOMPENSES EMPIRIQUES
# =====================================================

base_reward = {
    0: 0.193056,
    1: 0.224000,
    2: 0.422854,
    3: 0.304307
}

policy_effect = {
    0: {"Austerity": 0.08, "Stimulus": -0.06, "Investment": 0.02, "Status_Quo": -0.04},
    1: {"Austerity": 0.01, "Stimulus": 0.03, "Investment": 0.08, "Status_Quo": 0.00},
    2: {"Austerity": -0.02, "Stimulus": 0.04, "Investment": 0.10, "Status_Quo": 0.03},
    3: {"Austerity": -0.03, "Stimulus": 0.06, "Investment": 0.08, "Status_Quo": 0.02}
}

rewards = {}

for s in range(4):
    rewards[s] = {}
    for a in actions:
        rewards[s][a] = base_reward[s] + policy_effect[s][a]

# =====================================================
# PARAMETRES
# =====================================================

gamma = 0.95

max_iter = 1000

tol = 1e-6


# =====================================================
# VALUE ITERATION
# =====================================================

n_states = len(states)

V = np.zeros(n_states)

for iteration in range(max_iter):

    V_old = V.copy()

    for s in range(n_states):

        action_values = []

        for a in actions:

            expected_future = np.sum(
                P[s] * V_old
            )

            value = (
                rewards[s][a]
                + gamma * expected_future
            )

            action_values.append(value)

        V[s] = max(action_values)

    if np.max(np.abs(V - V_old)) < tol:
        break


print("\nValeur optimale :\n")

for i, state in enumerate(states):

    print(
        f"{state:25s} : {V[i]:.2f}"
    )


# =====================================================
# POLITIQUE OPTIMALE
# =====================================================

policy = {}

for s in range(n_states):

    best_action = None

    best_value = -1e9

    for a in actions:

        expected_future = np.sum(
            P[s] * V
        )

        value = (
            rewards[s][a]
            + gamma * expected_future
        )

        if value > best_value:

            best_value = value

            best_action = a

    policy[states[s]] = best_action


print("\nPolitique optimale :\n")

for state, action in policy.items():

    print(
        f"{state:25s} -> {action}"
    )


# =====================================================
# EXPORT
# =====================================================

df_policy = pd.DataFrame({

    "Regime": list(policy.keys()),
    "Politique_Optimale": list(policy.values())

})

df_policy.to_excel(
    "outputs/mdp_optimal_policy.xlsx",
    index=False
)

print(
    "\nExport termine : outputs/mdp_optimal_policy.xlsx"
)
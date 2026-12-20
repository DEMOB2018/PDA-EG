import numpy as np
import pandas as pd

# =====================================================
# ETATS ET ACTIONS
# =====================================================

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

# =====================================================
# MATRICE DE TRANSITION HMM
# =====================================================

P = np.array([
    [0.857143, 0.0,      0.0,      0.142857],
    [0.0,      0.888889, 0.111111, 0.0],
    [0.111111, 0.0,      0.888889, 0.0],
    [0.20,     0.0,      0.20,     0.60]
])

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
    0: {"Austerity": 0.10, "Stimulus": -0.08, "Investment": -0.03, "Status_Quo": -0.05},
    1: {"Austerity": 0.01, "Stimulus": 0.03, "Investment": 0.08, "Status_Quo": 0.00},
    2: {"Austerity": -0.02, "Stimulus": 0.04, "Investment": 0.10, "Status_Quo": 0.03},
    3: {"Austerity": -0.03, "Stimulus": 0.06, "Investment": 0.08, "Status_Quo": 0.02}
}

R = np.zeros((len(states), len(actions)))

for s in range(len(states)):
    for a_idx, action in enumerate(actions):
        R[s, a_idx] = base_reward[s] + policy_effect[s][action]

# =====================================================
# PARAMETRES Q-LEARNING
# =====================================================

np.random.seed(42)

n_states = len(states)
n_actions = len(actions)

Q = np.zeros((n_states, n_actions))

alpha = 0.05
gamma = 0.95
epsilon = 0.01
n_episodes = 200000
horizon = 100

# =====================================================
# APPRENTISSAGE
# =====================================================

for episode in range(n_episodes):

    state = np.random.randint(n_states)  # regime actuel : Reprise_reequilibrage

    for t in range(horizon):

        # epsilon-greedy
        if np.random.rand() < epsilon:
            action = np.random.randint(n_actions)
        else:
            action = np.argmax(Q[state])

        # transition selon la matrice HMM
        next_state = np.random.choice(
            np.arange(n_states),
            p=P[state]
        )

        reward = R[state, action]

        Q[state, action] = Q[state, action] + alpha * (
            reward
            + gamma * np.max(Q[next_state])
            - Q[state, action]
        )

        state = next_state

# =====================================================
# POLITIQUE OPTIMALE
# =====================================================

optimal_actions = np.argmax(Q, axis=1)

print("\nQ-table :")
print(pd.DataFrame(Q, index=states, columns=actions))

print("\nPolitique optimale Q-Learning :")

results = []

for s, state_name in enumerate(states):
    best_action = actions[optimal_actions[s]]

    print(f"{state_name:25s} -> {best_action}")

    results.append({
        "Regime": state_name,
        "Politique_Optimale_Q_Learning": best_action
    })

df_results = pd.DataFrame(results)

df_results.to_excel(
    "outputs/q_learning_policy.xlsx",
    index=False
)

print("\nExport termine : outputs/q_learning_policy.xlsx")
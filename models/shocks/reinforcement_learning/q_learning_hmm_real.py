import numpy as np
import pandas as pd

# =====================================================
# ETATS HMM REELS
# =====================================================

states = [
    "Stress_macro",
    "Expansion_macro"
]

actions = [
    "Austerity",
    "Stimulus",
    "Investment",
    "Status_Quo"
]

# =====================================================
# MATRICE REELLE
# =====================================================

P = np.array([
    [0.947368, 0.052632],
    [0.111111, 0.888889]
])

P_actions = {

    "Austerity": np.array([
        [0.857143, 0.142857],
        [0.500000, 0.500000]
    ]),

    "Investment": np.array([
        [0.714286, 0.285714],
        [0.111111, 0.888889]
    ]),

    "Status_Quo": np.array([
        [0.888889, 0.111111],
        [0.500000, 0.500000]
    ]),

    "Stimulus": np.array([
        [0.750000, 0.250000],
        [0.500000, 0.500000]
    ])
}
# =====================================================
# RECOMPENSES
# =====================================================

base_reward = {
    0: 0.261503,  # Stress_macro
    1: 0.341627   # Expansion_macro
}
# =====================================================
# Q-LEARNING
# =====================================================

n_states = len(states)
n_actions = len(actions)

Q = np.zeros((n_states, n_actions))

alpha = 0.05
gamma = 0.95
epsilon = 0.01

n_episodes = 200000
horizon = 20

np.random.seed(42)

for episode in range(n_episodes):

    state = np.random.randint(n_states)

    for t in range(horizon):

        if np.random.rand() < epsilon:
            action = np.random.randint(n_actions)
        else:
            action = np.argmax(Q[state])

        action_name = actions[action]

        next_state = np.random.choice(
            n_states,
            p=P_actions[action_name][state]
        )

        reward = base_reward[next_state]

        Q[state, action] += alpha * (
            reward
            + gamma * np.max(Q[next_state])
            - Q[state, action]
        )

        state = next_state

# =====================================================
# RESULTATS
# =====================================================

q_df = pd.DataFrame(
    Q,
    index=states,
    columns=actions
)

print("\nQ-table :")
print(q_df)

policy = {}

for i, state in enumerate(states):

    best_action = actions[np.argmax(Q[i])]

    policy[state] = best_action

print("\nPolitique optimale Q-Learning :")

for state, action in policy.items():

    print(f"{state:25s} -> {action}")

# =====================================================
# EXPORT
# =====================================================

pd.DataFrame({
    "Regime": list(policy.keys()),
    "Politique_Q_Learning": list(policy.values())
}).to_excel(
    "outputs/q_learning_hmm_real_policy.xlsx",
    index=False
)

print(
    "\nExport termine : outputs/q_learning_hmm_real_policy.xlsx"
)
import numpy as np

# =========================
# ÉTATS MACROÉCONOMIQUES
# =========================

states = [
    "Crise",
    "Transition",
    "Stabilite",
    "Reprise"
]

# =========================
# ACTIONS GOUVERNEMENTALES
# =========================

actions = [
    "Austerity",
    "Stimulus",
    "Investment",
    "Status_Quo"
]

print("\nÉtats :")
print(states)

print("\nActions :")
print(actions)

# =========================
# RÉCOMPENSES ÉCONOMIQUES
# =========================

rewards = {
    "Crise": {
        "Austerity": 5,
        "Stimulus": -2,
        "Investment": 3,
        "Status_Quo": -5
    },

    "Transition": {
        "Austerity": 2,
        "Stimulus": 4,
        "Investment": 6,
        "Status_Quo": 1
    },

    "Stabilite": {
        "Austerity": 1,
        "Stimulus": 5,
        "Investment": 8,
        "Status_Quo": 6
    },

    "Reprise": {
        "Austerity": -3,
        "Stimulus": 7,
        "Investment": 10,
        "Status_Quo": 5
    }
}

print("\nRécompenses :")
for state in states:
    print(state, rewards[state])

# =========================
# MATRICES DE TRANSITION PAR ACTION
# Ordre des états :
# Crise, Transition, Stabilite, Reprise
# =========================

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

print("\nVérification des matrices de transition :")
for action, P in transition_matrices.items():
    print(f"\nAction : {action}")
    print(P)
    print("Somme des lignes :", P.sum(axis=1))

# =========================
# VALUE ITERATION
# =========================

def value_iteration(states, actions, rewards, transition_matrices, gamma=0.95, theta=1e-6):

    V = np.zeros(len(states))

    while True:
        delta = 0

        for i, state in enumerate(states):

            v_old = V[i]

            q_values = []

            for action in actions:
                P = transition_matrices[action]

                q = rewards[state][action] + gamma * np.dot(P[i], V)

                q_values.append(q)

            V[i] = max(q_values)

            delta = max(delta, abs(v_old - V[i]))

        if delta < theta:
            break

    policy = []

    for i, state in enumerate(states):

        q_values = {}

        for action in actions:
            P = transition_matrices[action]
            q = rewards[state][action] + gamma * np.dot(P[i], V)
            q_values[action] = q

        best_action = max(q_values, key=q_values.get)
        policy.append(best_action)

    return V, policy


V, policy = value_iteration(
    states,
    actions,
    rewards,
    transition_matrices,
    gamma=0.95
)

print("\nQ-values en état Crise :")

i = states.index("Crise")

for action in actions:
    P_action = transition_matrices[action]
    q = rewards["Crise"][action] + 0.999 * np.dot(P_action[i], V)
    print(f"{action} : {q:.2f}")

print("\nValeurs optimales :")
for state, value in zip(states, V):
    print(f"{state} : {value:.2f}")

print("\nPolitique optimale :")
for state, action in zip(states, policy):
    print(f"{state} -> {action}")

# =========================
# SENSIBILITÉ AU FACTEUR GAMMA
# =========================

gammas = np.linspace(0.50, 0.999, 50)

print("\nAnalyse de sensibilité au facteur gamma :")

previous_action_crise = None

for gamma in gammas:

    V_g, policy_g = value_iteration(
        states,
        actions,
        rewards,
        transition_matrices,
        gamma=gamma
    )

    action_crise = policy_g[states.index("Crise")]

    print(f"Gamma = {gamma:.3f} | Crise -> {action_crise}")

    if previous_action_crise is not None:
        if previous_action_crise != action_crise:
            print(
                f"\n>>> Basculement détecté autour de gamma = {gamma:.3f} : "
                f"{previous_action_crise} -> {action_crise}"
            )

    previous_action_crise = action_crise
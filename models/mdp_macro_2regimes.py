import numpy as np

# =========================
# ÉTATS MACROÉCONOMIQUES
# =========================

states = [
    "Expansion_macro",
    "Stabilisation_Post_Choc"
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

    "Expansion_macro": {

        "Austerity": 0.30,
        "Stimulus": 0.33,
        "Investment": 0.38,
        "Status_Quo": 0.34
    },

    "Stabilisation_Post_Choc": {

        "Austerity": 0.28,
        "Stimulus": 0.25,
        "Investment": 0.31,
        "Status_Quo": 0.26
    }
}

print("\nRécompenses :")
for state in states:
    print(state, rewards[state])

# =========================
# MATRICES DE TRANSITION PAR ACTION
# Ordre des états :
# Expansion_macro, Stabilisation_Post_Choc
# =========================

transition_matrices = {

    "Austerity": np.array([
        [0.90, 0.10],
        [0.15, 0.85]
    ]),

    "Stimulus": np.array([
        [0.93, 0.07],
        [0.20, 0.80]
    ]),

    "Investment": np.array([
        [0.96, 0.04],
        [0.25, 0.75]
    ]),

    "Status_Quo": np.array([
        [0.9474, 0.0526],
        [0.1111, 0.8889]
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

print("\nQ-values par état :")

for state in states:

    i = states.index(state)

    print(f"\nÉtat : {state}")

    for action in actions:
        P_action = transition_matrices[action]
        q = rewards[state][action] + 0.95 * np.dot(P_action[i], V)
        print(f"{action} : {q:.4f}")

# =========================
# SENSIBILITÉ AU FACTEUR GAMMA
# =========================

gammas = np.linspace(0.50, 0.999, 50)

print("\nAnalyse de sensibilité au facteur gamma :")

previous_policy = None

for gamma in gammas:

    V_g, policy_g = value_iteration(
        states,
        actions,
        rewards,
        transition_matrices,
        gamma=gamma
    )

    print(f"\nGamma = {gamma:.3f}")

    for state, action in zip(states, policy_g):
        print(f"{state} -> {action}")

    if previous_policy is not None:
        if previous_policy != policy_g:
            print(
                f"\n>>> Basculement de politique détecté autour de gamma = {gamma:.3f}"
            )
            print(f"Ancienne politique : {previous_policy}")
            print(f"Nouvelle politique : {policy_g}")

    previous_policy = policy_g.copy()
import numpy as np


def value_iteration(
    states,
    rewards,
    transition_matrices,
    gamma=0.95,
    epsilon=1e-6,
    max_iter=1000
):

    n_states = len(states)

    V = np.zeros(n_states)

    policy = [""] * n_states

    state_index = {
        state: i
        for i, state in enumerate(states)
    }

    for iteration in range(max_iter):

        delta = 0

        V_new = np.copy(V)

        for state in states:

            s = state_index[state]

            action_values = []

            possible_actions = rewards[state].keys()

            for action in possible_actions:

                P = transition_matrices[action]

                reward = rewards[state][action]

                value = reward + gamma * np.dot(P[s], V)

                action_values.append(
                    (action, value)
                )

            best_action, best_value = max(
                action_values,
                key=lambda x: x[1]
            )

            V_new[s] = best_value

            policy[s] = best_action

            delta = max(
                delta,
                abs(V_new[s] - V[s])
            )

        V = V_new

        if delta < epsilon:
            break

    return V, policy

def compute_q_values(
    states,
    rewards,
    transition_matrices,
    V,
    gamma=0.95
):
    import pandas as pd

    state_index = {
        state: i
        for i, state in enumerate(states)
    }

    rows = []

    for state in states:
        s = state_index[state]

        for action in rewards[state]:
            P = transition_matrices[action]
            reward = rewards[state][action]

            q = reward + gamma * np.dot(P[s], V)

            rows.append({
                "State": state,
                "Action": action,
                "Q_Value": q
            })

    return pd.DataFrame(rows)
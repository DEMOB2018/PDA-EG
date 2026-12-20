import numpy as np
import pandas as pd


def simulate_hmm_regimes(
    hidden_states,
    n_simulations=1000,
    horizon=20,
    seed=42
):

    np.random.seed(seed)

    unique_states = sorted(list(set(hidden_states)))

    state_to_idx = {
        state: i for i, state in enumerate(unique_states)
    }

    idx_to_state = {
        i: state for state, i in state_to_idx.items()
    }

    n_states = len(unique_states)

    transition_counts = np.zeros((n_states, n_states))

    for i in range(len(hidden_states) - 1):

        s1 = state_to_idx[hidden_states[i]]
        s2 = state_to_idx[hidden_states[i + 1]]

        transition_counts[s1, s2] += 1

    row_sums = transition_counts.sum(axis=1, keepdims=True)

    transition_matrix = np.divide(
        transition_counts,
        row_sums,
        out=np.zeros_like(transition_counts),
        where=row_sums != 0
    )

    for i in range(n_states):
        if transition_matrix[i].sum() == 0:
            transition_matrix[i, i] = 1.0

    simulations = []

    for sim in range(n_simulations):

        current_state = hidden_states[0]

        trajectory = [current_state]

        for t in range(horizon):

            current_idx = state_to_idx[current_state]

            next_idx = np.random.choice(
                n_states,
                p=transition_matrix[current_idx]
            )

            current_state = idx_to_state[next_idx]

            trajectory.append(current_state)

        simulations.append(trajectory)

    df_sim = pd.DataFrame(simulations)

    return transition_matrix, df_sim
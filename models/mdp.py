import pandas as pd
import numpy as np

class MDP:

    def __init__(self, actions_df):

        self.actions_df = actions_df

        self.states = list(
            actions_df["State"].unique()
        )

        self.actions = list(
            actions_df["Action"].unique()
        )

    def print_summary(self):

        print("\n=== MDP SUMMARY ===")

        print("\nÉtats :")
        print(self.states)

        print("\nActions :")
        print(self.actions)

        print("\nTable des actions :")
        print(self.actions_df)


def simulate_optimal_policy(
    states,
    policy,
    transition_matrices,
    start_state,
    n_steps=20,
    seed=42
):
    import numpy as np
    import pandas as pd

    np.random.seed(seed)

    current_state = start_state

    state_index = {
        state: i
        for i, state in enumerate(states)
    }

    rows = []

    for t in range(n_steps):
        action = policy[states.index(current_state)]
        P = transition_matrices[action]
        s = state_index[current_state]

        next_state = np.random.choice(
            states,
            p=P[s]
        )

        rows.append({
            "t": t,
            "State": current_state,
            "Action": action,
            "Next_State": next_state
        })

        current_state = next_state

    return pd.DataFrame(rows)

def monte_carlo_optimal_policy(
    states,
    policy,
    transition_matrices,
    start_state,
    n_steps=20,
    n_simulations=1000,
    seed=42
):

    import numpy as np
    import pandas as pd

    np.random.seed(seed)

    state_index = {
        state: i
        for i, state in enumerate(states)
    }

    simulations = []

    for sim in range(n_simulations):

        current_state = start_state

        trajectory = [current_state]

        for t in range(n_steps):

            action = policy[states.index(current_state)]

            P = transition_matrices[action]

            s = state_index[current_state]

            next_state = np.random.choice(
                states,
                p=P[s]
            )

            trajectory.append(next_state)

            current_state = next_state

        simulations.append(trajectory)

    return pd.DataFrame(simulations)
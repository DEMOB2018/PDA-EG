import numpy as np
import copy


def search_best_continuous_action(
    env,
    n_candidates=1000,
    seed=42
):
    np.random.seed(seed)

    best_action = None
    best_reward = -np.inf
    best_next_state = None

    initial_state = copy.deepcopy(env.state)

    for i in range(n_candidates):

        # Restaurer le même état initial à chaque test
        env.state = copy.deepcopy(initial_state)

        action = {
            "investment_rate": np.random.uniform(0, 1),
            "saving_rate": np.random.uniform(0, 1),
            "subsidy_rate": np.random.uniform(0, 1)
        }

        next_state, reward, done = env.step(action)

        if reward > best_reward:
            best_reward = reward
            best_action = action
            best_next_state = copy.deepcopy(next_state)

    # Restaurer l'état initial
    env.state = copy.deepcopy(initial_state)

    return best_action, best_reward, best_next_state
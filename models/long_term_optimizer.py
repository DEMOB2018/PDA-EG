import numpy as np

from models.multi_period_planner import (
    evaluate_long_term_policy
)


def search_best_long_term_policy(
    env,
    n_candidates=1000,
    horizon=20,
    seed=42
):

    np.random.seed(seed)

    best_action = None

    best_total_reward = -np.inf

    best_trajectory = None

    for i in range(n_candidates):

        action = {
            "investment_rate": np.random.uniform(0, 1),
            "saving_rate": np.random.uniform(0, 1),
            "subsidy_rate": np.random.uniform(0, 1)
        }

        if (
            action["investment_rate"]
            + action["saving_rate"]
            + action["subsidy_rate"]
            > 1
        ):
            continue

        total_reward, trajectory = (
            evaluate_long_term_policy(
                env,
                action,
                horizon=horizon
            )
        )

        if total_reward > best_total_reward:

            best_total_reward = total_reward

            best_action = action

            best_trajectory = trajectory

    return (
        best_action,
        best_total_reward,
        best_trajectory
    )
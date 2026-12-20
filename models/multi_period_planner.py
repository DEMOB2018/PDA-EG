import numpy as np
import copy


def evaluate_long_term_policy(
    env,
    action,
    horizon=20
):

    env_copy = copy.deepcopy(env)

    total_reward = 0

    trajectory = []

    for t in range(horizon):

        next_state, reward, done = env_copy.step(action)

        total_reward += reward

        trajectory.append({
            "t": t,
            "growth": next_state["growth"],
            "deficit": next_state["deficit"],
            "reserves": next_state["reserves"],
            "inflation": next_state["inflation"],
            "reward": reward
        })

    return total_reward, trajectory
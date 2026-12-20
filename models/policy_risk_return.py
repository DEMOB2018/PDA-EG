import numpy as np
import pandas as pd


def evaluate_policy_risk_return(
    transition_matrix,
    rewards,
    states,
    actions,
    n_simulations=5000,
    horizon=30,
    seed=42
):

    np.random.seed(seed)

    results = []

    n_states = len(states)

    for action in actions:

        cumulative_rewards = []

        for sim in range(n_simulations):

            current_state = 0

            total_reward = 0

            for t in range(horizon):

                state_name = states[current_state]

                reward = rewards[state_name][action]

                total_reward += reward

                next_state = np.random.choice(
                    n_states,
                    p=transition_matrix[current_state]
                )

                current_state = next_state

            cumulative_rewards.append(total_reward)

        cumulative_rewards = np.array(cumulative_rewards)

        mean_reward = cumulative_rewards.mean()

        volatility = cumulative_rewards.std()

        var_5 = np.percentile(cumulative_rewards, 5)

        cvar_5 = cumulative_rewards[
            cumulative_rewards <= var_5
        ].mean()

        results.append({
            "Policy": action,
            "Mean_Return": mean_reward,
            "Volatility": volatility,
            "VaR_5": var_5,
            "CVaR_5": cvar_5
        })

    df_results = pd.DataFrame(results)

    return df_results
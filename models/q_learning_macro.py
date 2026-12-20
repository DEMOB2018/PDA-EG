import numpy as np
import pandas as pd


def q_learning_macro(
    states,
    actions,
    transition_matrices,
    rewards,
    alpha=0.1,
    gamma=0.95,
    epsilon=0.2,
    n_episodes=5000,
    horizon=20,
    seed=42
):

    np.random.seed(seed)

    n_states = len(states)
    n_actions = len(actions)

    Q = np.zeros((n_states, n_actions))

    rewards_history = []

    for episode in range(n_episodes):

        # Décroissance progressive de epsilon
        epsilon = max(0.01, epsilon * 0.9995)

        episode_reward = 0

        current_state_idx = np.random.choice(n_states)

        for t in range(horizon):

            current_state = states[current_state_idx]

            # Exploration / exploitation
            if np.random.rand() < epsilon:
                action_idx = np.random.choice(n_actions)
            else:
                action_idx = np.argmax(Q[current_state_idx])

            action = actions[action_idx]

            # Récompense
            reward = rewards[current_state][action]

            episode_reward += reward

            # Transition probabiliste
            probabilities = transition_matrices[action][current_state_idx]

            next_state_idx = np.random.choice(
                n_states,
                p=probabilities
            )

            # Mise à jour Q-Learning
            best_future_value = np.max(Q[next_state_idx])

            Q[current_state_idx, action_idx] += alpha * (
                reward
                + gamma * best_future_value
                - Q[current_state_idx, action_idx]
            )

            current_state_idx = next_state_idx

        rewards_history.append(episode_reward)

    # Politique optimale finale
    optimal_actions = []

    for i, state in enumerate(states):

        best_action_idx = np.argmax(Q[i])

        optimal_actions.append({
            "State": state,
            "Best_Action": actions[best_action_idx],
            "Q_Value": Q[i, best_action_idx]
        })

    q_table = pd.DataFrame(
        Q,
        index=states,
        columns=actions
    )

    policy = pd.DataFrame(optimal_actions)

    return q_table, policy, rewards_history
# models/hmm_conditioned_rl.py

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from hmmlearn.hmm import GaussianHMM


# =====================================================
# 1) DONNÉES MACRO
# =====================================================

data = pd.DataFrame({
    "inflation": [4.2, 5.1, 6.8, 3.9, 4.5, 7.2, 5.8, 3.6],
    "croissance": [3.5, 3.1, 2.0, 4.0, 3.7, 1.8, 2.5, 4.2],
    "deficit": [1.0, 3.5, 8.5, 1.4, 2.0, 9.0, 6.0, 1.2],
    "reserves": [85, 82, 70, 93, 90, 68, 75, 95],
    "petrole": [57, 60, 66, 63, 65, 55, 58, 70]
})


# =====================================================
# 2) HMM : DÉTECTION DES RÉGIMES MACRO
# =====================================================

features = ["inflation", "croissance", "deficit", "reserves", "petrole"]

scaler = StandardScaler()
X = scaler.fit_transform(data[features])

hmm_model = GaussianHMM(
    n_components=3,
    covariance_type="full",
    n_iter=1000,
    random_state=42
)

hmm_model.fit(X)

hidden_states = hmm_model.predict(X)

data["regime_hmm"] = hidden_states

regime_names = {
    0: "Transition_fragile",
    1: "Expansion_petroliere",
    2: "Stress_budgetaire"
}

data["regime_name"] = data["regime_hmm"].map(regime_names)

print("\nRégimes détectés par le HMM :")
print(data[features + ["regime_name"]])


# =====================================================
# 3) ÉTATS MDP
# =====================================================

states_macro = [
    "Crise",
    "Transition",
    "Stabilite",
    "Expansion"
]

regimes_hmm = [
    "Transition_fragile",
    "Expansion_petroliere",
    "Stress_budgetaire"
]

actions = [
    "Austerity",
    "Stimulus",
    "Investment",
    "Status_Quo"
]


# État augmenté : X = (état macro, régime HMM)
augmented_states = []

for s in states_macro:
    for z in regimes_hmm:
        augmented_states.append((s, z))


# =====================================================
# 4) FONCTION POUR CLASSER L'ÉTAT MACRO
# =====================================================

def classify_macro_state(row):
    """
    Classe l'économie en Crise, Transition, Stabilite ou Expansion.
    Règles simples à adapter selon votre thèse.
    """

    if row["deficit"] >= 7 or row["reserves"] < 75:
        return "Crise"

    elif row["deficit"] >= 4:
        return "Transition"

    elif row["croissance"] >= 4 and row["deficit"] <= 2:
        return "Expansion"

    else:
        return "Stabilite"


data["macro_state"] = data.apply(classify_macro_state, axis=1)

print("\nÉtats macro classés :")
print(data[["macro_state", "regime_name"]])


# =====================================================
# 5) RÉCOMPENSE ÉCONOMIQUE
# =====================================================

def reward_function(row, action):
    """
    Récompense macroéconomique.
    Plus la croissance et les réserves sont élevées, mieux c'est.
    Plus l'inflation, le déficit et le coût de la politique sont élevés, moins c'est bon.
    """

    policy_cost = {
        "Austerity": 1,
        "Stimulus": 5,
        "Investment": 3,
        "Status_Quo": 0
    }

    reward = (
        0.4 * row["croissance"]
        - 0.3 * row["inflation"]
        - 0.5 * row["deficit"]
        + 0.05 * row["reserves"]
        - 0.4 * policy_cost[action]
    )

    return reward


# =====================================================
# 6) Q-LEARNING CONDITIONNÉ PAR HMM
# =====================================================

Q = {}

for state in augmented_states:
    Q[state] = {}
    for action in actions:
        Q[state][action] = 0.0


alpha = 0.1      # taux d'apprentissage
gamma = 0.95     # facteur d'actualisation
epsilon = 0.2    # exploration
n_episodes = 10000

np.random.seed(42)


def choose_action(state):
    """
    Politique epsilon-greedy.
    """

    if np.random.rand() < epsilon:
        return np.random.choice(actions)

    return max(Q[state], key=Q[state].get)


for episode in range(n_episodes):

    for t in range(len(data) - 1):

        current_macro = data.loc[t, "macro_state"]
        current_regime = data.loc[t, "regime_name"]

        next_macro = data.loc[t + 1, "macro_state"]
        next_regime = data.loc[t + 1, "regime_name"]

        current_state = (current_macro, current_regime)
        next_state = (next_macro, next_regime)

        action = choose_action(current_state)

        reward = reward_function(data.loc[t], action)

        best_next_q = max(Q[next_state].values())

        Q[current_state][action] = Q[current_state][action] + alpha * (
            reward + gamma * best_next_q - Q[current_state][action]
        )


# =====================================================
# 7) POLITIQUE OPTIMALE
# =====================================================

policy = {}

for state in augmented_states:
    best_action = max(Q[state], key=Q[state].get)
    policy[state] = best_action


print("\nPolitique optimale conditionnée par les régimes HMM :")

for state, action in policy.items():
    print(f"Etat macro = {state[0]:12s} | Regime HMM = {state[1]:22s} -> Politique optimale = {action}")

# =====================================================
# 8) TABLEAU FINAL
# =====================================================

policy_table = []

for state, action in policy.items():
    policy_table.append({
        "Etat_macro": state[0],
        "Regime_HMM": state[1],
        "Politique_optimale": action,
        "Q_value": Q[state][action]
    })

df_policy = pd.DataFrame(policy_table)

print("\nTableau final :")
print(df_policy)

df_policy.to_excel("outputs/politique_optimale_hmm_rl.xlsx", index=False)

print("\nExport terminé : outputs/politique_optimale_hmm_rl.xlsx")
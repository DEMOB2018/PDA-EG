import numpy as np
import pandas as pd


# =====================================================
# MATRICES EMPIRIQUES
# =====================================================

P_AUSTERITY = np.array([
    [0.857143, 0.142857],
    [0.500000, 0.500000]
])

P_INVESTMENT = np.array([
    [0.714286, 0.285714],
    [0.111111, 0.888889]
])


# =====================================================
# PARAMETRES
# =====================================================

n_simulations = 100000

horizon = 15      # 2025 -> 2040

initial_state = 0

np.random.seed(42)


# =====================================================
# MONTE CARLO
# =====================================================

def simulate(P):

    final_states = []

    for _ in range(n_simulations):

        state = initial_state

        for t in range(horizon):

            state = np.random.choice(
                [0, 1],
                p=P[state]
            )

        final_states.append(state)

    return np.array(final_states)


# =====================================================
# AUSTERITY
# =====================================================

aust = simulate(P_AUSTERITY)

aust_prob = pd.Series(
    aust
).value_counts(
    normalize=True
).sort_index()

print("\nAUSTERITY 2040")
print(aust_prob)


# =====================================================
# INVESTMENT
# =====================================================

inv = simulate(P_INVESTMENT)

inv_prob = pd.Series(
    inv
).value_counts(
    normalize=True
).sort_index()

print("\nINVESTMENT 2040")
print(inv_prob)


# =====================================================
# COMPARAISON
# =====================================================

comparison = pd.DataFrame({

    "Regime": [
        "Stress_macro",
        "Expansion_macro"
    ],

    "Austerity": aust_prob.values,

    "Investment": inv_prob.values

})

print("\nComparaison 2040 :")
print(comparison)

comparison.to_excel(
    "outputs/policy_2040_comparison.xlsx",
    index=False
)

print(
    "\nExport termine : outputs/policy_2040_comparison.xlsx"
)
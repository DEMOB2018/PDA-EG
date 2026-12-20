import pandas as pd
import numpy as np


# =====================================================
# 1. LECTURE DES REGIMES HMM REELS
# =====================================================

df = pd.read_excel(
    "outputs/hmm_international_real_regimes.xlsx"
)

# Garder seulement l'Algérie
df = df[df["Country"] == "Algeria"].copy()

df = df.sort_values("Year").reset_index(drop=True)


# =====================================================
# 2. CONSTRUCTION D'UNE POLITIQUE PROXY
# =====================================================

def classify_policy(row):
    """
    Politique proxy construite à partir des variables macro.
    À améliorer plus tard avec dépenses publiques réelles.
    """

    if row["Current_Account"] < 0 and row["Government_Debt"] > 35:
        return "Austerity"

    elif row["GDP_Growth"] < 2 and row["Current_Account"] < 0:
        return "Stimulus"

    elif row["GDP_Growth"] >= 3 and row["Current_Account"] > 0:
        return "Investment"

    else:
        return "Status_Quo"


df["Policy_Proxy"] = df.apply(classify_policy, axis=1)


print("\nPolitiques proxy :")
print(df[["Year", "HMM_Regime", "Policy_Proxy"]])


# =====================================================
# 3. CALCUL DES MATRICES DE TRANSITION PAR POLITIQUE
# =====================================================

states = sorted(df["HMM_Regime"].unique())
actions = sorted(df["Policy_Proxy"].unique())

transition_matrices = {}

for action in actions:

    counts = pd.DataFrame(
        1,
        index=states,
        columns=states
    )

    subset = df[df["Policy_Proxy"] == action]

    for i in range(len(df) - 1):

        current_action = df.loc[i, "Policy_Proxy"]

        if current_action != action:
            continue

        s = df.loc[i, "HMM_Regime"]
        s_next = df.loc[i + 1, "HMM_Regime"]

        counts.loc[s, s_next] += 1

    P_action = counts.div(
        counts.sum(axis=1),
        axis=0
    ).fillna(0)

    transition_matrices[action] = P_action

    print("\n" + "=" * 50)
    print(f"Politique : {action}")
    print("=" * 50)

    print("\nTransitions observees :")
    print(counts)

    print("\nMatrice probabiliste :")
    print(P_action)

    P_action.to_excel(
        f"outputs/transition_matrix_{action}.xlsx"
    )


# =====================================================
# 4. EXPORT GLOBAL
# =====================================================

df.to_excel(
    "outputs/algeria_policy_proxy_regimes.xlsx",
    index=False
)

print("\nExport termine : outputs/algeria_policy_proxy_regimes.xlsx")
import numpy as np
import pandas as pd


def estimate_dynamic_transition_matrix(df_dynamic_regimes, n_regimes=3):

    df = df_dynamic_regimes.sort_values(
        ["Window_Start", "Year"]
    ).copy()

    transition_counts = np.zeros((n_regimes, n_regimes))

    for window_start, group in df.groupby("Window_Start"):

        regimes = group["Dynamic_Regime"].values

        for i in range(len(regimes) - 1):
            from_regime = regimes[i]
            to_regime = regimes[i + 1]
            transition_counts[from_regime, to_regime] += 1

    row_sums = transition_counts.sum(axis=1, keepdims=True)

    transition_matrix = np.divide(
        transition_counts,
        row_sums,
        out=np.zeros_like(transition_counts),
        where=row_sums != 0
    )

    return transition_matrix
import numpy as np
import pandas as pd


def forecast_regime_probabilities(
        transition_matrix,
        initial_state=1,
        horizon=10):

    """
    Projection probabiliste des régimes futurs

    Etats:
    0 = Reprise
    1 = Stress
    2 = Expansion
    """

    state_names = [
        "Reprise",
        "Stress",
        "Expansion"
    ]

    x = np.zeros(3)

    x[initial_state] = 1

    forecasts = []

    for t in range(horizon):

        x = x @ transition_matrix

        dominant = state_names[
            np.argmax(x)
        ]

        forecasts.append({

            "Year":
            2026+t,

            "P_Reprise":
            x[0],

            "P_Stress":
            x[1],

            "P_Expansion":
            x[2],

            "Dominant_Regime":
            dominant

        })

    return pd.DataFrame(
        forecasts
    )
import numpy as np
import pandas as pd


def run_scenario_forecast(
        transition_matrix,
        scenario="base",
        horizon=10):

    P = transition_matrix.copy()

    # ajustement des probabilités

    if scenario=="oil_shock":

        # hausse du stress
        P[1,1] *= 1.25
        P[1,:] /= P[1,:].sum()

    elif scenario=="high_oil":

        # hausse expansion
        P[1,2] *= 1.5
        P[1,:] /= P[1,:].sum()

    elif scenario=="recession":

        P[0,1] *= 1.5
        P[0,:] /= P[0,:].sum()


    state_names = [
        "Reprise",
        "Stress",
        "Expansion"
    ]

    x = np.array([0,1,0])

    results=[]

    for t in range(horizon):

        x = x @ P

        results.append({

            "Year":2026+t,

            "Scenario":scenario,

            "P_Reprise":x[0],

            "P_Stress":x[1],

            "P_Expansion":x[2],

            "Dominant":
            state_names[
                np.argmax(x)
            ]
        })

    return pd.DataFrame(results)
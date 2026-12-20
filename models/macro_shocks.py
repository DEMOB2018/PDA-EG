import numpy as np


def apply_macro_shock(state, shock_type):

    shocked_state = state.copy()

    if shock_type == "oil_crash":

        shocked_state["oil_price"] *= 0.5
        shocked_state["growth"] -= 2
        shocked_state["deficit"] += 4
        shocked_state["reserves"] -= 15

    elif shock_type == "inflation_spike":

        shocked_state["inflation"] += 5
        shocked_state["growth"] -= 1

    elif shock_type == "financial_crisis":

        shocked_state["growth"] -= 3
        shocked_state["deficit"] += 6
        shocked_state["reserves"] -= 20

    elif shock_type == "geopolitical_shock":

        shocked_state["oil_price"] += 25
        shocked_state["inflation"] += 3
        shocked_state["deficit"] += 2

    return shocked_state
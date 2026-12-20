import numpy as np


class ContinuousMacroEnv:

    def __init__(self):

        self.reset()

    def reset(self):

        self.state = {
            "growth": 3.0,
            "deficit": 5.0,
            "reserves": 80.0,
            "inflation": 4.0,
            "oil_price": 70.0
        }

        return self.state

    def step(self, action):

        invest = action["investment_rate"]
        save = action["saving_rate"]
        subsidy = action["subsidy_rate"]

        growth_change = (
            3*invest
            -1.5*save
            -0.2*self.state["inflation"]
            -0.05*self.state["deficit"]
            +0.03*self.state["oil_price"]
            +np.random.normal(0,0.3)
        )

        deficit_change = (
            4*invest
            +2*subsidy
            -3*save
            -0.03*self.state["oil_price"]
        )

        reserve_change = (
            2*save
            +0.08*self.state["oil_price"]
            -0.5*invest
        )

        inflation_change = (
            1.5*subsidy
            +0.3*growth_change
            -0.2*save
            +np.random.normal(0,0.1)
        )

        self.state["growth"] += growth_change

        self.state["deficit"] += deficit_change

        self.state["reserves"] += reserve_change

        self.state["inflation"] += inflation_change

        reward = (
            2 * self.state["growth"]
            - 1.5 * self.state["deficit"]
            + 0.5 * self.state["reserves"]
            - 0.8 * self.state["inflation"]
        )

        done = False

        return self.state, reward, done
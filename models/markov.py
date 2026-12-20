import numpy as np
import pandas as pd


class DTMC:

    def __init__(self, df):

        self.df = df

        self.states = list(df["From"].drop_duplicates())

        self.index = {
            s: i for i, s in enumerate(self.states)
        }

        n = len(self.states)

        self.P = np.zeros((n, n))

        for _, row in df.iterrows():

            i = self.index[row["From"]]
            j = self.index[row["To"]]

            self.P[i, j] = row["Probability"]

    def print_matrix(self):

        print("États :", self.states)

        print("\nMatrice P :")

        print(self.P)

    def n_step(self, x, n):

        return x @ np.linalg.matrix_power(self.P, n) 

    def stationary_distribution(self):

        eigvals, eigvecs = np.linalg.eig(self.P.T)

        idx = np.argmin(np.abs(eigvals - 1))

        stationary = np.real(eigvecs[:, idx])

        stationary = stationary / stationary.sum()

        return stationary  
        def expected_reward(self, rewards, distribution):

            r = np.array([
            rewards[state]
            for state in self.states
        ])

        return distribution @ r 

    def simulate_path(self, start_state, n_steps, seed=None):

        if seed is not None:
            np.random.seed(seed)

        current_state = start_state
        path = [current_state]

        for _ in range(n_steps):

            i = self.index[current_state]

            next_state = np.random.choice(
                self.states,
                p=self.P[i]
            )

            path.append(next_state)

            current_state = next_state

        return path

    def simulate_many_paths(self, start_state, n_steps, n_simulations, seed=None):

        if seed is not None:
            np.random.seed(seed)

        paths = []

        for _ in range(n_simulations):
            path = self.simulate_path(
                start_state=start_state,
                n_steps=n_steps,
                seed=None
            )
            paths.append(path)

        return paths
    def expected_reward(
        self,
        rewards,
        distribution
    ):

        r = np.array([
            rewards[state]
            for state in self.states
        ])

        return distribution @ r
import numpy as np
from hmmlearn import hmm
from sklearn.preprocessing import StandardScaler


def train_hmm(observations, n_states=3):

    scaler = StandardScaler()

    observations_scaled = scaler.fit_transform(
        observations
    )

    model = hmm.GaussianHMM(
        n_components=n_states,
        covariance_type="full",
        n_iter=1000,
        random_state=42
    )

    model.fit(
        observations_scaled
    )

    hidden_states = model.predict(
        observations_scaled
    )

    return (
        model,
        hidden_states
    )
import numpy as np
from hmmlearn import hmm
from sklearn.preprocessing import StandardScaler


def train_hmm(observations, n_states=3):

    scaler = StandardScaler()

    observations_scaled = scaler.fit_transform(
        observations
    )

    model = hmm.GaussianHMM(
        n_components=n_states,
        covariance_type="full",
        n_iter=1000,
        random_state=42
    )

    model.fit(
        observations_scaled
    )

    hidden_states = model.predict(
        observations_scaled
    )

    return (
        model,
        hidden_states
    )
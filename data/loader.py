from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
EXCEL_FILE = BASE_DIR / "excel" / "Budget_MDP.xlsx"

def load_global():
    df = pd.read_excel(EXCEL_FILE, sheet_name="Global", header=0)

    df.columns = df.columns.astype(str).str.strip()

    df = df[["Paramètre", "Valeur"]].dropna()

    return dict(zip(df["Paramètre"], df["Valeur"]))


def load_markov_dtmc():
    df = pd.read_excel(EXCEL_FILE, sheet_name="Markov", header=0)

    df.columns = df.columns.astype(str).str.strip()

    df = df[["From", "To", "Probability"]].dropna()

    df["From"] = df["From"].astype(str).str.strip()
    df["To"] = df["To"].astype(str).str.strip()
    df["Probability"] = pd.to_numeric(df["Probability"], errors="coerce")

    return df.dropna()

def load_rewards():
    df = pd.read_excel(EXCEL_FILE, sheet_name="Rewards")

    df.columns = df.columns.astype(str).str.strip()

    df["State"] = df["State"].astype(str).str.strip()
    df["Reward"] = pd.to_numeric(df["Reward"], errors="coerce")

    df = df.dropna(subset=["State", "Reward"])

    return dict(zip(df["State"], df["Reward"]))

def load_actions():
    return pd.read_excel(EXCEL_FILE, sheet_name="Actions")


def load_transition_matrix(sheet_name):
    df = pd.read_excel(EXCEL_FILE, sheet_name=sheet_name)

    # Nettoyer les noms de colonnes
    df.columns = df.columns.str.strip()

    # Nettoyer les textes dans From et To
    df["From"] = df["From"].astype(str).str.strip()
    df["To"] = df["To"].astype(str).str.strip()

    # Convertir Probability en numérique
    df["Probability"] = pd.to_numeric(df["Probability"], errors="coerce")

    states = ["Crise", "Transition", "Stabilite", "Expansion"]

    P_df = pd.DataFrame(0.0, index=states, columns=states)

    for _, row in df.iterrows():
        from_state = row["From"]
        to_state = row["To"]
        probability = row["Probability"]

        if from_state in states and to_state in states:
            P_df.loc[from_state, to_state] = probability

    row_sums = P_df.sum(axis=1)

    if not np.allclose(row_sums, 1.0):
        raise ValueError(
            f"Erreur dans {sheet_name} : chaque ligne doit sommer à 1.\n"
            f"Matrice obtenue :\n{P_df}\n"
            f"Sommes trouvées : {row_sums.values}"
        )

    return P_df.to_numpy(dtype=float)

def load_all_transition_matrices():

    actions_df = load_actions()

    actions = actions_df["Action"].unique()

    matrices = {}

    for action in actions:

        sheet_name = f"P_{action}"

        matrices[action] = load_transition_matrix(sheet_name)

    return matrices

def load_mdp_rewards():

    df = pd.read_excel(
        EXCEL_FILE,
        sheet_name="Actions"
    )

    rewards = {}

    for _, row in df.iterrows():

        state = str(row["State"]).strip()
        action = str(row["Action"]).strip()
        reward = float(row["Reward"])

        if state not in rewards:
            rewards[state] = {}

        rewards[state][action] = reward

    return rewards

def load_observations(file_path):
    import pandas as pd
    df = pd.read_excel(file_path, sheet_name="observations")
   
    variables = [
    "Inflation",
    "GDP_Growth",
    "Budget_Deficit",
    "FX_Reserves",
    "Oil_Price",
    "Exchange_Rate"
]

    observations = df[variables].dropna().values

    return df, observations
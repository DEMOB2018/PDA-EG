import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def export_markov_results(config, states, P, xn, pi, final_freq):
    output_file = OUTPUT_DIR / "markov_results.xlsx"

    df_config = pd.DataFrame(list(config.items()), columns=["Paramètre", "Valeur"])

    df_P = pd.DataFrame(P, index=states, columns=states)

    df_xn = pd.DataFrame({
        "État": states,
        "Distribution_après_horizon": xn
    })

    df_pi = pd.DataFrame({
        "État": states,
        "Distribution_stationnaire": pi
    })

    df_freq = pd.DataFrame({
        "État": list(final_freq.keys()),
        "Fréquence_Monte_Carlo": list(final_freq.values())
    })

    with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
        df_config.to_excel(writer, sheet_name="Global", index=False)
        df_P.to_excel(writer, sheet_name="Matrice_P")
        df_xn.to_excel(writer, sheet_name="Distribution_Horizon", index=False)
        df_pi.to_excel(writer, sheet_name="Stationnaire", index=False)
        df_freq.to_excel(writer, sheet_name="Monte_Carlo", index=False)

    print(f"\nRésultats exportés vers : {output_file}")

def export_bellman_results(states, values, policy):
    import pandas as pd
    from pathlib import Path

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    df = pd.DataFrame({
        "State": states,
        "Optimal_Action": policy,
        "Value": values
    })

    output_file = output_dir / "bellman_results.xlsx"

    df.to_excel(output_file, index=False)

    print(f"Résultats Bellman exportés vers : {output_file}")

def export_optimal_policy_trajectory(trajectory_df):
    from pathlib import Path

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    output_file = output_dir / "optimal_policy_trajectory.xlsx"

    trajectory_df.to_excel(output_file, index=False)

    print(f"Trajectoire optimale exportée vers : {output_file}")
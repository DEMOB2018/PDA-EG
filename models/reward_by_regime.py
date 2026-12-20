import pandas as pd

regimes = pd.read_excel("outputs/hmm_algeria_final.xlsx")
rewards = pd.read_excel("outputs/macro_rewards.xlsx")

df = regimes.merge(
    rewards[["Year", "Reward"]],
    on="Year"
)

summary = (
    df
    .groupby("HMM_Regime")["Reward"]
    .mean()
)

print(summary)

summary.to_excel(
    "outputs/reward_by_regime_2states.xlsx"
)

print("\nExport termine : outputs/reward_by_regime_2states.xlsx")
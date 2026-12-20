def generate_policy_recommendation(
    current_regime,
    learned_policy_kmeans,
    df_policy_risk,
    best_action_lt,
    shock_state=None
):

    discrete_policy = learned_policy_kmeans[
        learned_policy_kmeans["State"] == current_regime
    ]["Best_Action"].values[0]

    best_risk_policy = df_policy_risk.sort_values(
        by=["Mean_Return", "Volatility"],
        ascending=[False, True]
    ).iloc[0]["Policy"]

    recommendation = {
        "Current_Regime": current_regime,
        "Discrete_RL_Policy": discrete_policy,
        "Best_Risk_Return_Policy": best_risk_policy,
        "Continuous_Long_Term_Action": best_action_lt,
        "Shock_Context": shock_state is not None
    }

    return recommendation
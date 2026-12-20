import pandas as pd

# =====================================================
# REGIME ACTUEL
# =====================================================

regime_actuel = "Reprise_reequilibrage"

# =====================================================
# MONTE CARLO
# =====================================================

mc = pd.read_excel(
    "outputs/monte_carlo_regime_distribution.xlsx"
)

mc.columns = ["Regime", "Probabilite"]

regime_names = {
    0: "Stress_budgetaire",
    1: "Consolidation_macro",
    2: "Expansion_petroliere",
    3: "Reprise_reequilibrage"
}

mc["Regime_Name"] = mc["Regime"].map(regime_names)
mc["Probabilite_%"] = mc["Probabilite"] * 100

# =====================================================
# POLITIQUE OPTIMALE
# =====================================================

policy = pd.read_excel(
    "outputs/q_learning_policy.xlsx"
)

# =====================================================
# RISQUE
# =====================================================

stress_prob = float(
    mc.loc[
        mc["Regime"] == 0,
        "Probabilite"
    ].iloc[0]
)

if stress_prob > 0.50:
    risk_level = "ELEVE"

elif stress_prob > 0.30:
    risk_level = "MODERE A ELEVE"

else:
    risk_level = "FAIBLE"

# =====================================================
# RECOMMANDATION
# =====================================================

recommended_policy = (
    policy.loc[
        policy["Regime"] == regime_actuel,
        "Politique_Optimale_Q_Learning"
    ]
    .iloc[0]
)

# =====================================================
# AFFICHAGE
# =====================================================

print("=" * 50)

print("TABLEAU DE BORD DECISIONNEL")

print("=" * 50)

print("\nRegime actuel :")
print(regime_actuel)

print("\nProbabilites futures :\n")

print(mc[["Regime_Name", "Probabilite_%"]])

print("\nPolitique optimale :\n")

print(policy)

print("\nRisque global :")
print(risk_level)

print("\nRecommandation :")
print(recommended_policy)

print("=" * 50)
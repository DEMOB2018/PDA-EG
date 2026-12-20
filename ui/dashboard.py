import os
import glob
import matplotlib.pyplot as plt
import matplotlib.image as mpimg


class Dashboard:

    def __init__(self):
        self.kpis = {}
        self.figures = []

    def update_kpis(
            self, 
            regime,
            policy,
            reward, 
            var95):
        self.kpis["Regime"] = regime
        self.kpis["Policy"] = policy
        self.kpis["Utilité cumulative (score)"] = reward
        self.kpis["VaR95"] = var95

     # AJOUTER CETTE METHODE
    def add_ordered_figures(self, folder="outputs"):

        ordered_files = [
            ("markov_graph.png", "1. Graphe de transition Markov"),
            ("markov_distributions.png", "2. Distributions Markov"),
            ("optimal_policy.png", "3. Valeur optimale et politique optimale"),
            ("gamma_policy_sensitivity.png", "4. Sensibilite au facteur gamma"),
            ("q_values_heatmap.png", "5. score décisionnel interne "),
            ("optimal_policy_trajectory.png", "6. Trajectoire sous politique optimale"),
            ("cumulative_rewards_distribution.png", "7. Distribution des gains cumules"),
            ("risk_return_frontier_enriched.png", "8. Frontiere risque / rendement"),
            ("q_learning_convergence.png", "9. Convergence Q-Learning"),
            ("bellman_vs_qlearning.png", "10. Comparaison Bellman vs Q-Learning"),
            ("bellman_vs_qlearning_heatmap.png", "11. Heatmap Bellman vs Q-Learning"),
            ("dynamic_regimes_plot.png", "12. Regimes dynamiques"),
            ("kmeans_regimes.png", "13. KMeans par année"),
            ("kmeans_centroids.png", "14. Centroïdes KMeans"),
            ("hmm_states.png", "15. États HMM"),
            ("dynamic_mc.png", "16. Monte Carlo dynamique"),
            ("dynamic_rl.png", "17. RL conditionnel aux régimes"),
            ("regime_forecast.png", "18. Prévision prospective des régimes"),
            ("scenario_comparison.png", "19. Comparaison des scénarios")
                    ]

        import os

        for filename, title in ordered_files:

            path = os.path.join(folder, filename)

            if os.path.exists(path):
                self.figures.append((path, title))
            else:
                print(f"[WARNING] Figure introuvable : {path}")
    
    def generate_diagnostic(self):

        reward = self.kpis["Utilité cumulative (score)"]
        var95 = self.kpis["VaR95"]
        regime = self.kpis["Regime"]
        policy = self.kpis["Policy"]

        # ==========================
        # Niveau de risque
        # ==========================

        if var95 < 1200:
            risk = "Faible"

        elif var95 < 1500:
            risk = "Moyen"

        else:
            risk = "Elevé"


        # ==========================
        # Horizon recommandé
        # ==========================

        if policy == "Austerity":
            horizon = "Court / moyen terme"

        elif policy == "Invest":
            horizon = "Long terme"

        elif policy == "Stimulus":
            horizon = "Court terme"

        else:
            horizon = "Défensif"


        # ==========================
        # Confiance
        # ==========================

        confidence = (
            reward/(reward+var95)
        )*100


        print("\nDiagnostic automatique :")

        print(
            f"• Risque actuel : {risk}"
        )

        print(
            f"• Régime dominant : {regime}"
        )

        print(
            f"• Politique recommandée : {policy}"
        )

        print(
            f"• Horizon recommandé : {horizon}"
        )

        print(
            f"• Niveau de confiance : {confidence:.1f}%"
        )

    def explain_figure(self, title):

        explanations = {
            "1.": "Lecture : chaque fleche indique une probabilite de transition entre deux etats macroeconomiques.",
            "2.": "Lecture : comparer les distributions theorique, stationnaire et Monte Carlo.",
            "3.": "Lecture : la hauteur des barres represente la valeur Bellman ; le texte indique l'action optimale.",
            "4.": "Lecture : gamma mesure l'importance accordee au futur. Plus gamma est eleve, plus la decision privilegie le long terme.",
            "5.": "Lecture : les zones les plus intenses indiquent les meilleures actions selon les Q-values.",
            "6.": "Lecture : ce graphique suit l'evolution du systeme sous politique optimale.",
            "7.": "Lecture : le centre represente le gain moyen attendu ; les queues representent les scenarios extremes.",
            "8.": "Lecture : plus une politique est haute, plus son rendement est eleve ; plus elle est a droite, plus elle est risquee.",
            "9.": "Lecture : la stabilisation de la courbe indique que le Q-Learning converge vers une politique coherente.",
            "10.": "Lecture : ce graphique compare les decisions Bellman et Q-Learning pour chaque etat.",
            "11.": "Lecture : cette heatmap visualise les concordances et divergences entre Bellman et Q-Learning.",
            "12.": "Lecture : chaque point represente un regime detecte sur une fenetre glissante.",
            "13.": "Lecture : Chaque point représente le régime macroéconomique dominant pour une année donnée.",
            "14.": "Lecture : les regimes 0, 1 et 2 sont les clusters KMeans. Une valeur positive signifie une variable au-dessus de la moyenne standardisee ; une valeur negative signifie une variable en dessous.",
            "15.": "Lecture : les etats HMM representent des regimes caches non directement observables.",
            "16.": "Lecture : ce graphique montre la probabilite d'etre dans chaque regime au cours du temps.",
            "17.": "Lecture : ce graphique indique clairement l'action optimale apprise pour chaque regime dynamique.",
            "18.": "Lecture : chaque courbe représente la probabilité prévue d'être dans un régime futur. La baisse de P(Stress) indique une amélioration progressive, mais Stress reste dominant sur l'horizon projeté.",
            #"19.": "Lecture : Chaque courbe représente l'évolution prévue de P(Stress).Une courbe plus basse indique une diminution plus rapide du risque macroéconomique. Le scénario pétrole élevé améliore les perspectives, tandis qu'un choc pétrolier augmente la persistance du régime Stress.",
            "19.": "Lecture : ce graphique compare l'évolution du risque macroéconomique selon plusieurs scénarios. P(Stress) représente la probabilité future de rester dans un régime économique sous tension. Une courbe plus basse traduit une amélioration plus rapide. Le scénario pétrole élevé réduit progressivement le risque, tandis qu'un choc pétrolier augmente sa persistance. En 2035 : Base ≈ 41 % Pétrole élevé ≈ 38 % Choc pétrolier ≈ 45 %",

        }

        for key, text in explanations.items():
            if title.startswith(key):
                return text

        return "Description non disponible."

        #print(f"\n{title}")

    def display(self):

        print("\n===== DASHBOARD =====")

        for k, v in self.kpis.items():
            print(f"{k}: {v}")

        self.generate_diagnostic()

        for path, title in self.figures:

           description = self.explain_figure(
               title
               )

           img = mpimg.imread(path)

           fig = plt.figure(figsize=(11, 8))

           ax_img = fig.add_axes([0.05, 0.20, 0.90, 0.68])
           ax_img.imshow(img)
           ax_img.axis("off")

           fig.suptitle(
                title,
                fontsize=18,
                fontweight="bold",
                y=0.97
            )

           ax_text = fig.add_axes([0.08, 0.04, 0.84, 0.10])
           ax_text.axis("off")

           ax_text.text(
                0.02,
                0.5,
                description,
                fontsize=12,
                style="italic",
                wrap=True
            )

           plt.show() 

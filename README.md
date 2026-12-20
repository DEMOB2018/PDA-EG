# PDA-EG: A Probabilistic Decision Architecture for Economic Governance under Uncertainty --> -->

Author: M'Hamed Bokhari (Independent Researcher, Algiers, Algeria)
ORCID: 0009-0003-3838-8231

## Overview

This repository contains the official Python implementation, processed macroeconomic datasets, and simulation scripts accompanying the research paper:
Bokhari, M. PDA-EG: A Probabilistic Decision Architecture for Economic Governance under Uncertainty.
PDA-EG is a modular, five-layer decision-support framework that integrates:
1. Data & Observation Layer: Preprocessing and z-score standardization of annual macroeconomic indicators.
2. Perception Layer: Latent macroeconomic regime identification using Gaussian Hidden Markov Models (HMM).
3. State Representation & Decision Layer: Regime-transition dynamics via Markov Chains, introduction of the Macroeconomic Regime Persistence Index (MRPI), and sequential policy optimization via Markov Decision Processes (MDP) and Bellman value iteration.
4. Learning & Adaptation Layer: Model-free adaptive policy learning via Q-Learning (α = 0.1, γ = 0.95, ε = 0.20).
5. Evaluation & Prospective Layer: Long-term policy robustness and downside-risk evaluation across 10,000 Monte Carlo simulation runs.

## Empirical Case Studies

The framework is validated on annual macroeconomic time series (GDP growth, inflation, public debt, foreign-exchange reserves, exchange rate, external debt, current-account balance, and oil prices) for three resource-dependent economies:
• Algeria (1997–2023)
• Norway (1997–2023)
• Saudi Arabia (1997–2025)

Repository Structure

Afficher le code
Télécharger le diagramme au format SVG

Installation & Usage

1. Clone the repository:bash
git clone https://github.com/[VOTRE-PSEUDO]/PDA-EG.git
cd PDA-EG
Utilisez le code avec précaution.
2. Install the required packages:bash
pip install -r requirements.txt
Utilisez le code avec précaution.
3. Run the main analytical pipeline from the src/ directory to reproduce regime inference, MRPI computation, Bellman optimization, Q-Learning convergence, and Monte Carlo simulations.

Citation

If you use this code or framework in your research, please cite:
bibtex
@software{bokhari_pdaeg,
  author       = {Bokhari, M'Hamed},
  title        = {{PDA-EG: A Probabilistic Decision Architecture for Economic Governance under Uncertainty}},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {[VOTRE-DOI-ZENODO]}
}
Utilisez le code avec précaution.

License

This project is licensed under the MIT License.

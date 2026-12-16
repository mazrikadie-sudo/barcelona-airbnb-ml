# 🏠 Barcelona Airbnb: pricing and licence-risk models

One Airbnb dataset, two clients and eleven milestones, covering data cleaning, leakage audits, regression, classification, ensembles, PyTorch networks and text features.

**Authors:** Khadidja Mazri & Sokayna Chaoui, Master 1 Management de l'IA en santé (MIAS), Centrale Lille & ILIS

**Data:** [Inside Airbnb](https://insideairbnb.com/), Barcelona snapshot of 24 June 2026 (15,293 listings, 4,595 hosts)

## Two clients, two questions

| Client | Question | Final model | Result (cross-validation by host) |
|---|---|---|---|
| **B · Property manager** | What nightly price should we set for a new flat? | Ridge regression on log price, short stays | R² **0.608** [0.470, 0.746], typical error **±29%** |
| **A · City council** | Which listings should we inspect for a missing tourist licence? | Random forest, 14 tabular features | AUC **0.923** [0.892, 0.954]; all 200 top-ranked listings unlicensed (vs 33% at random) |

## Key findings

- **Split by host.** A random split would have put 77.9% of test listings next to flats from the same host.
- **A score that looks too good is a bug.** A naive model reached R² 0.999 because three columns contained the price.
- **Define the target for the client.** The listed price is quoted for the minimum stay, so short and monthly rentals were mixed. Re-scoping lowered R² from 0.81 to an honest 0.61.
- **Simple models held up.** Gradient boosting, a PyTorch MLP, a regularisation ablation and text features all stayed within noise of the random forest. Every comparison used paired, fold-by-fold tests.
- **Check subgroups.** The licence model was weakest in Ciutat Vella, the district with the most at-risk listings.
- **Check the text for leaks.** 5% of listing descriptions contained the registration number, so it was masked before modelling.

## Methods

Group K-fold cross-validation by host · leak-free scikit-learn pipelines · baselines first · nested tuning · confidence intervals, host bootstrap and the Nadeau–Bengio corrected test · cost-based decision threshold · permutation importance · model cards · NumPy backpropagation checked against PyTorch autograd · PyTorch MLP · TF-IDF and learned text embeddings · fusion models

**Stack:** Python · pandas · NumPy · scikit-learn · PyTorch · Matplotlib

## About this notebook

- It was written for a course repository and imports helper modules (`src/`) and raw data (`data/raw/`) that are not included here. The outputs from the original run are kept, so you can read it without running it.
- The sealed test set (20% of hosts) was never used in these milestones.
- From M7 to M10, code comments and printed labels are in French; all explanations are in English.

## Data licence

Inside Airbnb data is shared under a Creative Commons Attribution 4.0 International licence.

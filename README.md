# CS360 Data Science Project: ATP Tennis Match Outcome & Surface Analysis

## Project Overview
This project analyzes professional ATP tennis matches from 2000 to 2026 to predict match outcomes and evaluate how court surfaces, match format, and dynamic player momentum impact match predictability.

## Dataset
- **Source:** [ATP Tennis 2000 - 2026 Daily Update (Kaggle)](https://www.kaggle.com/datasets/dissfya/atp-tennis-2000-2023daily-pull)
- **Description:** Contains 60,000+ ATP Tour matches (filtered to **53,447 matches** with complete rankings and ATP ranking points) including tournament level, surface type, court condition (indoor/outdoor), player rankings, points, and match results.

## Guiding Questions
1. **Match Outcome Prediction:** Can machine learning models (Logistic Regression, Naive Bayes, KNN, Random Forest, Neural Networks, and Gradient Boosting) outperform ATP rankings using strictly pre-match features?
2. **Baseline Comparison:** How much lift do engineered domain features and dynamic Elo ratings provide over the standard heuristic of always predicting the higher-ranked player wins?
3. **Surface & Format Analysis:** How does model accuracy vary across Hard, Clay, and Grass courts, as well as Best-of-3 vs. Best-of-5 Grand Slam matches?

![Full Model Comparison](figures/05_all_models_cv_comparison.png)

## Key Results & Progression

| Stage | Notebook | Model & Feature Set | Test Accuracy | ROC-AUC |
| :--- | :--- | :--- | :---: | :---: |
| **1. Heuristic Baseline** | `01_eda_and_baseline.ipynb` | Predict higher ATP-ranked player wins | 65.6% | — |
| **2. Initial Linear Model** | `01_eda_and_baseline.ipynb` | Logistic Regression (`Rank_Diff`, `Surface`, `Court`, `Best of`) | 65.1% | 0.713 |
| **3. Tuned Tree Ensemble** | `03_model_training_and_tuning.ipynb` | Tuned Random Forest (`Log_Rank_Diff`, `Pts_Diff`, Surface Win Rate, 10-Match Form, H2H, Elo, Rest) | 67.2% | 0.737 |
| **4. Final CV-Selected Model** | `04_final_evaluation_and_comparison.ipynb` | **HistGradientBoosting + Dynamic Elo & Rest Days** | **67.63%** | **0.744** |

### Domain Insights from Error & Slice Analysis
* **Match Length Reduces Variance:** In **Best-of-5 Grand Slam** matches, model accuracy climbs to **73.6%** (vs. **66.1%** in Best-of-3 events), confirming that longer formats filter out short-term variance and favor the stronger player.
* **Surface Specialization Matters:** Adding leak-free historical surface win rates produced the largest accuracy lift over ATP rankings on **Grass courts (+2.8%)** and **Hard courts (+2.1%)**, where specialists frequently outperform their 52-week overall ranking.
* **Linear vs. Tree Models on Held-Out Test:** While `HistGradientBoosting` placed 1st in 5-fold CV (`67.23%`), evaluating all 6 model families on the held-out test set revealed that **Logistic Regression slightly surpassed it (`67.65%` vs. `67.63%`, `0.743` AUC)** while training in under 1 second—showing that domain-engineered features (`Log_Rank_Diff`, `Elo`, `Surface_WinRate`) captured the non-linear tennis dynamics cleanly.

## How to Run
1. Install dependencies: `pip install pandas numpy scikit-learn matplotlib seaborn jupyter`
2. Run the notebooks sequentially from top to bottom (`01_eda_and_baseline.ipynb` $\rightarrow$ `02_feature_engineering.ipynb` $\rightarrow$ `03_model_training_and_tuning.ipynb` $\rightarrow$ `04_final_evaluation_and_comparison.ipynb`). Each notebook reads from `data/` and writes intermediate datasets, metrics (`results/`), and figures (`figures/`) automatically.

## Repository Structure
* `01_eda_and_baseline.ipynb` — Chronological data cleaning (`53,447` complete matches), exploratory surface win-rate analysis, and baseline evaluation (`data/atp_cleaned.csv`, `results/01_baseline_results.csv`).
* `02_feature_engineering.ipynb` — Leak-free pre-match feature construction (`Log_Rank_Diff`, `Pts_Diff`, `Form10_Diff`, `Surface_WinRate_Diff`, `Exp_Diff`, `H2H_Diff`, `Elo_Diff`, `Elo_Prob`, and `Rest_Diff`) saved to `data/atp_features.csv`.
* `03_model_training_and_tuning.ipynb` — `GridSearchCV` hyperparameter tuning and 5-fold cross-validation across 6 model families (`KNN`, `Gaussian Naive Bayes`, `Logistic Regression`, `Random Forest`, `Neural Network (MLP)`, and `HistGradientBoosting`) with fit times logged to `results/03_cv_model_results.csv`.
* `04_final_evaluation_and_comparison.ipynb` — Combines saved CSV results, evaluates the final models on the held-out test set (`10,690` matches), runs format/surface slice analysis, and generates all slide-ready figures in `figures/`.
* `CS 360 Data Science Final Project.pdf` — Final presentation slide deck.
* `results/` — Programmatically generated CSV logs (`01_baseline_results.csv`, `03_cv_model_results.csv`, `04_final_comparison.csv`).
* `figures/` — Standalone evaluation plots (`eda_surface_win_rate.png`, `01_model_progression.png`, `02_roc_curve.png`, `03_slice_accuracy.png`, `04_confusion_matrix.png`, `05_all_models_cv_comparison.png`, `06_all_models_test_comparison.png`).

## Methodology & Leakage Prevention
* **Chronological Feature Construction:** All rolling form (`Form_10`), career surface win rates, head-to-head records, rest days, and Elo ratings are computed strictly from matches played *prior* to the target match date.
* **Pipeline Isolation:** `StandardScaler` and `OneHotEncoder(drop='first')` are encapsulated inside `scikit-learn` `Pipeline` objects fit exclusively on training folds, with the 20% stratified test set evaluated once at the end.

## AI Use
In accordance with the course AI policy:
- **Tools Used:** Gemini / GitHub Copilot
- **Purpose:** Brainstorming ideas, writing and debugging code, polishing explanations, and structuring repository documentation.
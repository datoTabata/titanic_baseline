# Titanic Baseline ML Pipeline

An end-to-end machine learning pipeline built to predict passenger survival rates using the classic Kaggle Titanic dataset. This project serves as a foundational baseline for exploratory data analysis, data imputation, and ensemble modeling.

## Project Architecture & Workflow
1. **Exploratory Data Analysis:** Visualized survival distributions across passenger classes and demographics using Seaborn.
2. **Data Cleansing:** Handled missing numeric indices (Age, Fare) using median imputation and categorical modes.
3. **Feature Engineering:** Aggregated individual family tracking features into a consolidated engineered dimension (`FamilySize`).
4. **Encoding:** Converted nominal strings into structured matrices via One-Hot Encoding.
5. **Modeling:** Trained a Supervised Random Forest Classifier (100 estimators).

## Performance Results
* **Local Validation Accuracy:** ~81.0%
* **Official Kaggle Leaderboard Score:** `0.76076` (76.08% prediction accuracy on unseen test data evaluation).

## Core Tech Stack
* Python
* Pandas & NumPy (Data Wrangling)
* Scikit-Learn (Model Construction & Validation)
* Seaborn & Matplotlib (Statistical Visualization)
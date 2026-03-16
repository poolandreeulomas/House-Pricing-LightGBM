# House Prices Prediction — Exploratory Modeling and Feature Engineering

## Overview

This project explores the **House Prices: Advanced Regression Techniques** dataset from Kaggle. The objective is to predict housing prices using structured tabular data while reproducing a workflow commonly used in competitive machine learning environments.

Rather than focusing exclusively on leaderboard performance, the primary goal of this project was to develop and understand a robust tabular machine learning workflow, including:

- Exploratory Data Analysis (EDA)
- Baseline model creation
- Feature engineering
- Model evaluation using cross-validation
- Hyperparameter optimization

The emphasis of this work is on methodology and experimentation rather than purely maximizing predictive performance.

---

# Dataset

The dataset comes from the Kaggle competition **House Prices: Advanced Regression Techniques**.

It contains detailed information about residential homes in Ames, Iowa, including:

- Structural features (size, number of rooms, floors)
- Quality ratings
- Neighborhood information
- Construction and renovation years
- Exterior materials and additional features

The target variable is:

`SalePrice`

which represents the final price of each house.

---

# Project Workflow

The project follows a structured machine learning pipeline inspired by common Kaggle practices.

## 1. Exploratory Data Analysis

The analysis began by studying the statistical and structural properties of the dataset:

- Distribution of the target variable
- Detection of skewness in numerical variables
- Correlation analysis
- Identification of conceptual feature groups such as size, quality, location, and condition

The target variable exhibited strong right skewness. To stabilize variance and improve regression performance, a log transformation was applied:

`log(SalePrice)`

---

## 2. Baseline Model

A baseline model was implemented using **LightGBM**, a gradient boosting framework well suited for tabular datasets.

The baseline pipeline included:

- One-hot encoding for categorical variables
- Cross-validation for robust performance estimation
- RMSE as the evaluation metric

Establishing a baseline allowed all subsequent experiments to be evaluated consistently.

---

## 3. Feature Engineering

Feature engineering was guided by domain reasoning and patterns observed during EDA.

Several categories of engineered features were explored.

### Size Aggregations

Examples include combining different structural measurements into more meaningful indicators:

`TotalSF = Basement + FirstFloor + SecondFloor`

### Feature Interactions

Interactions between quality and size variables were explored to capture economic relationships such as:

`OverallQual * LivingArea`

These interactions aim to model the fact that larger houses only command higher prices when quality is also high.

### Location-Based Aggregations

Neighborhood-based statistics were explored to capture geographic price variation.

---

## 4. Hyperparameter Optimization

The LightGBM model was optimized using **Optuna**, an automated hyperparameter tuning framework.

Parameters explored included:

- Learning rate
- Number of leaves
- Maximum tree depth
- Regularization parameters

This step attempted to improve model performance after feature engineering.

---

# Key Observations

Several important insights emerged during the analysis:

- `OverallQual` is one of the strongest predictors of house price.
- Living area and structural size features strongly correlate with the target.
- Neighborhood plays a major role in price distribution.
- Tree-based models already capture many feature interactions automatically, meaning not all engineered features produce measurable improvements.

---

# Limitations

Despite extensive experimentation, several challenges were encountered.

### Feature Accumulation

Feature engineering operations were performed directly on the working dataframe. This caused features from previous experiments to persist and accumulate, making it harder to isolate the effect of individual modifications.

### Potential Data Leakage

Certain aggregation features (such as neighborhood averages) were calculated using the full dataset rather than within cross-validation folds. This may introduce information leakage.

### Excessive Feature Expansion

A large number of engineered features were introduced simultaneously. Many of these features contained redundant information that tree-based models could already infer.

### Hyperparameter Tuning on a Changing Feature Space

Hyperparameters were optimized while the feature set was still evolving. Once features changed, the tuned parameters were no longer guaranteed to remain optimal.

---

# Future Improvements

Several improvements could strengthen the modeling pipeline.

### Improved Missing Value Handling

In this dataset, missing values often represent structural absence rather than missing information. Examples include:

- NoGarage
- NoPool
- NoBasement

Explicitly encoding these situations may improve model performance.

### Skew Correction for Numerical Features

Applying log transformations to highly skewed features such as:

- LotArea
- GrLivArea
- TotalSF

may improve model stability.

### Encoding Strategy

Categorical variables could be separated into:

- Ordinal features (label encoding)
- Nominal features (one-hot encoding)

This preserves the ordinal meaning of quality ratings.

### Model Ensembling

Top Kaggle solutions often combine multiple models, such as:

- LightGBM
- XGBoost
- ElasticNet
- Ridge regression

Ensembling helps reduce variance and often improves predictive performance.

---

# Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- LightGBM
- Optuna
- Matplotlib
- Seaborn

---

# Learning Outcome

The most valuable result of this project is the development of a structured experimental mindset for tabular machine learning.

The workflow implemented follows the iterative process commonly used in Kaggle competitions and real-world ML projects:

`EDA → Baseline → Feature Engineering → Model Optimization → Evaluation`

Even when performance improvements were limited, the experimentation process provided valuable insights into:

- designing machine learning experiments
- understanding model behavior
- avoiding data leakage
- structuring feature engineering pipelines
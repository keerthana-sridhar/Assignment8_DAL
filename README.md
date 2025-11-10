# Assignment8_DAL
# Bike Sharing Demand Prediction using Ensemble Learning

## Overview

This project applies and compares three key ensemble learning methods — **Bagging**, **Boosting**, and **Stacking** — on the [Bike Sharing Demand Dataset (UCI Machine Learning Repository)](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset).

The objective is to predict the **total number of rented bikes (`cnt`)** using various **temporal** and **weather-related** features.  
The notebook illustrates how different ensemble techniques handle the **bias–variance trade-off** and demonstrates how combining multiple models can lead to more accurate and stable regression results than any individual model.

---

## Approach

### 1. Data Preparation
- Load and preprocess the hourly bike-sharing dataset.
- Remove irrelevant columns: `instant`, `dteday`, `casual`, and `registered`.
- Perform **One-Hot Encoding** for categorical variables such as `season`, `weathersit`, `mnth`, and `hr`.
- Split the dataset into **training** and **testing** sets.

---

### 2. Baseline Modeling
- Train the following baseline models:
  - **Decision Tree Regressor** with a maximum depth of 6.
  - **Linear Regression** model.
- Evaluate performance using **Root Mean Squared Error (RMSE)** on the test data to select the baseline reference model.

---

### 3. Ensemble Techniques
- **Bagging Regressor:** Implements 50 Decision Trees to reduce variance using bootstrap aggregation.  
- **Gradient Boosting Regressor:** Builds trees sequentially to minimize bias and improve prediction accuracy.  
- **Stacking Regressor:** Combines multiple base learners (K-Nearest Neighbors, Bagging, and Boosting) with a **Ridge Regression** meta-learner for optimized final predictions.

---

### 4. Evaluation and Analysis
- Compute and compare **RMSE** scores across all models: baseline, bagging, boosting, and stacking.
- Discuss results with respect to **bias–variance reduction** and **model diversity**.
- Identify the best-performing model and provide insights into why it outperforms the others.

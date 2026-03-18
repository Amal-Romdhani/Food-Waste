# 🍽️ Optimizing Food Waste Management in Restaurants
### Machine Learning Project — DevDreamers Team

---

## 📌 Overview

This project analyzes and predicts food waste in restaurants using a complete machine learning pipeline — from data cleaning and exploration to advanced clustering, classification, regression, and model evaluation.

**Dataset:** [Food Wastage Data in Restaurant](https://www.kaggle.com/datasets/trevinhannibal/food-wastage-data-in-restaurant) (Kaggle)
**Entries:** 1,782 rows | **Features:** 11 variables | **Notebook cells:** 130

---

## 🎯 Objectives

1. **Classify food waste** into Low / Moderate / High categories
2. **Predict the exact waste amount** (regression)
3. **Identify key factors** influencing waste
4. **Cluster restaurants** into natural waste profiles (K-Means, DBSCAN)
5. **Reduce dimensionality** and visualize data structure (PCA)

---

## 📁 File Structure

```
MachineLearningDevDreamers_FINAL_COMPLET.ipynb   ← Main notebook (130 cells)
best_model.pkl                                    ← Saved best model (generated at runtime)
README.md                                         ← This file
```

---

## 🗂️ Notebook Structure

| # | Section | Type | Description |
|---|---------|------|-------------|
| 1 | **Introduction** | Markdown | Project goals and dataset overview |
| 2 | **Data Understanding** | Code | Shape, dtypes, statistics, column descriptions |
| 3 | **Part 1 — Data Cleaning** | Code | Duplicate removal, missing values, column drops |
| 4 | **Part 2 — Data Transformation** | Code | One-Hot Encoding, Min-Max Normalization |
| 5 | **Part 3 — Feature Selection** | Code | Correlation matrix, target/feature split |
| 6 | **Section A — Richer EDA** | Code | Boxplots by event/food type, pairplot |
| 7 | **KNN** | Code | K-Nearest Neighbors, best K search, confusion matrix |
| 8 | **SVM** | Code | 4 kernels compared (linear, poly, rbf, sigmoid) |
| 9 | **K-Means Clustering** | Code | Elbow method, Silhouette score, cluster profiles |
| 10 | **🔵 PCA** | Code | Scree plot, 2D projection, feature loadings |
| 11 | **🟠 DBSCAN** | Code | K-distance graph, outlier detection, K-Means vs DBSCAN |
| 12 | **Decision Tree** | Code | Training, evaluation |
| 13 | **Random Forest** | Code | Training, evaluation |
| 14 | **XGBoost** | Code | Training, evaluation |
| 15 | **Section 6 — Full Metrics** | Code | Classification reports for all models |
| 16 | **Section 7 — Confusion Matrices** | Code | All models side by side |
| 17 | **Section 8 — Cross-Validation** | Code | 5-Fold CV for all models |
| 18 | **Section 9 — Feature Importance** | Code | Top features driving waste (Random Forest) |
| 19 | **Section 10 — Model Saving** | Code | Best model saved with `joblib` |
| 20 | **Section B — SMOTE** | Code | Class imbalance fix, improved recall on "High" class |
| 21 | **Section C — Regression** | Code | Predict exact waste amount (RF + XGB regressors) |
| 22 | **Section D — Hyperparameter Tuning** | Code | RandomizedSearchCV on Random Forest |
| 23 | **Section E — ROC / AUC Curves** | Code | One-vs-Rest ROC for all 3 classes |
| 24 | **Section F — Learning Curves** | Code | Overfitting/underfitting analysis |
| 25 | **Conclusion** | Markdown | Results summary, insights, recommendations |

---

## 🤖 Classification Model Performance

| Model | Accuracy |
|-------|----------|
| KNN (k=7) | 86.73% |
| SVM (linear) | 90.12% |
| SVM (rbf) | 89.20% |
| Decision Tree | 92.28% |
| **Random Forest** | **95.99%** |
| **XGBoost** | **95.99%** |

---

## 📊 Unsupervised Learning Summary

| Method | Result |
|--------|--------|
| **K-Means** | 3 clusters: *Low Waste*, *Moderate Waste*, *High Waste* |
| **DBSCAN** | Density-based clusters + automatic outlier detection |
| **PCA** | 2 components explain ~80% of variance |

---

## 📐 Regression Results (Exact Waste Amount)

| Model | MAE | RMSE | R² |
|-------|-----|------|----|
| RandomForestRegressor | — | — | — |
| XGBRegressor | — | — | — |

> Values are generated at runtime and displayed in Section C.

---

## 🔍 Key Insights

- **Number of Guests** and **Quantity of Food** are the strongest predictors of waste
- **Refrigeration** significantly reduces waste compared to ambient storage
- **DBSCAN** revealed outlier events with abnormally high waste not captured by K-Means
- **PCA** shows that 2 components are sufficient to visualize the main data structure
- **SMOTE** significantly improved recall on the underrepresented "High" waste class
- **Finger Food** events generate less waste than Buffet or Sit-down Dinners

---

## 💡 Practical Recommendations

1. Adjust food quantities based on **event type** and **expected guest count**
2. Prioritize **refrigeration** for perishable items
3. **Adapt the menu seasonally** to reduce unsold items
4. Prefer **Finger Food format** over Buffet when possible
5. Investigate **outlier events** flagged by DBSCAN for process improvement

---

## 🛠️ Requirements

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost imbalanced-learn joblib kagglehub
```

### Main Libraries

| Library | Usage |
|---------|-------|
| `pandas` / `numpy` | Data manipulation |
| `scikit-learn` | ML models, preprocessing, PCA, DBSCAN, evaluation |
| `xgboost` | XGBoost classifier & regressor |
| `imbalanced-learn` | SMOTE oversampling |
| `matplotlib` / `seaborn` | Visualization |
| `joblib` | Model serialization |
| `kagglehub` | Dataset download |

---

## ▶️ How to Run

1. **Install dependencies:**
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn xgboost imbalanced-learn joblib kagglehub
   ```

2. **Open the notebook:**
   ```bash
   jupyter notebook MachineLearningDevDreamers_FINAL_COMPLET.ipynb
   ```

3. **Run all cells in order**

> ⚠️ Sections B → D → E → F depend on outputs from earlier sections — always run top to bottom.
> ⚠️ A Kaggle API key is required to download the dataset via `kagglehub`.
> ⚠️ DBSCAN `eps` parameter (default `0.8`) can be tuned based on the K-Distance Graph output.

---

## 👥 Authors

**DevDreamers Team**

---

## 📄 License

This project is for educational purposes.

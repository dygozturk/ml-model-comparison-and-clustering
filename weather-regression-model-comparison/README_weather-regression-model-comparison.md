# 🌦 Weather Regression Model Comparison

This project predicts a continuous target variable and compares multiple
regression models: - **Linear Regression** - **Ridge Regression** -
**Lasso Regression** - **Random Forest Regressor**

It also includes handling missing values and evaluating models using
common regression metrics.

------------------------------------------------------------------------

## ✅ What's Included

-   Data loading & inspection
-   Missing value analysis
-   Imputation (median for numeric, mode for categorical)
-   Dropping high-missing columns (optional)
-   Train/test split
-   Feature scaling (for linear models)
-   Model benchmarking:
    -   MSE, MAE, R²
-   Basic plots for model comparison

------------------------------------------------------------------------

## 📦 Dataset

Place your dataset file here:

    data/weatherAUS.csv

> Note: The dataset is not committed to GitHub by default
> (size/licensing).

------------------------------------------------------------------------

## 🛠️ Setup

``` bash
pip install -r requirements.txt
```

------------------------------------------------------------------------

## ▶️ Run

``` bash
python src/regression.py
```

------------------------------------------------------------------------

## 📁 Suggested Structure

    weather-regression-model-comparison/
    ├─ src/
    │  └─ regression.py
    ├─ data/
    │  └─ weatherAUS.csv      # ignored by git
    ├─ requirements.txt
    └─ README.md

------------------------------------------------------------------------

## 🔮 Improvements (optional)

-   Use ColumnTransformer + Pipeline
-   Add cross-validation (KFold)
-   Tune RandomForest hyperparameters
-   Add feature importance / SHAP analysis

------------------------------------------------------------------------

## 👩‍💻 Author

**Duygu Öztürk**\
GitHub: https://github.com/dygozturk

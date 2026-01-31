# 📦 Machine Learning Projects (Data Mining Portfolio)

This repository contains three focused mini-projects demonstrating
end-to-end machine learning workflows: - **Supervised Classification:**
Wine Quality (Decision Tree vs Random Forest) - **Unsupervised
Learning:** Spotify Tracks Clustering (K-Means + Elbow & Silhouette) -
**Regression Benchmarking:** Weather Prediction (Linear / Ridge / Lasso
/ Random Forest)

> ✅ Datasets are **not** committed by default (size/licensing).\
> Place the dataset file into each project's `data/` folder as described
> below.

------------------------------------------------------------------------

## 📁 Projects

### 1) Wine Quality Classification

**Path:** `wine-quality-classification/`\
**Goal:** Predict wine quality (binary) and compare Decision Tree vs
Random Forest.

# 🍷 Wine Quality Classification (Decision Tree vs Random Forest)

This project performs **binary classification** on the Wine Quality
dataset and compares: - **Decision Tree** - **Random Forest**

The workflow includes preprocessing, train/validation/test split,
feature scaling, evaluation metrics, and confusion matrix analysis.

------------------------------------------------------------------------

## ✅ What's Included

-   Binary target transformation (low vs high quality)
-   Train/Validation/Test split (70/15/15)
-   Feature standardization (StandardScaler)
-   Model training & evaluation:
    -   Accuracy, Precision, Recall, F1
    -   Confusion Matrix
-   Model comparison summary

------------------------------------------------------------------------

## 📦 Dataset

Source: Kaggle --- *Wine Quality Dataset*\
Download the dataset and place it here:

    data/WineQT.csv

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
python src/train.py
```

------------------------------------------------------------------------

## 📁 Suggested Structure

    wine-quality-classification/
    ├─ src/
    │  └─ train.py
    ├─ data/
    │  └─ WineQT.csv      # ignored by git
    ├─ reports/
    │  └─ report.pdf      # optional
    ├─ requirements.txt
    └─ README.md

------------------------------------------------------------------------

## 🔮 Improvements (optional)

-   Add hyperparameter tuning (GridSearchCV)
-   Add ROC-AUC and PR-AUC metrics
-   Save trained models with joblib
-   Add feature importance plots

------------------------------------------------------------------------

### 2) Spotify K-Means Clustering

**Path:** `spotify-kmeans-clustering/`\
**Goal:** Cluster tracks using K-Means; choose best `k` with Elbow
Method & Silhouette Score.

# 🎵 Spotify Tracks Clustering (K-Means)

This project applies **K-Means clustering** to Spotify track data using
numerical features (example: popularity, duration). It also demonstrates
how to choose the number of clusters **k** using: - **Elbow Method** -
**Silhouette Score**

------------------------------------------------------------------------

## ✅ What's Included

-   Data loading & quick inspection
-   Missing value check
-   Feature standardization (StandardScaler)
-   K-Means training for multiple k values
-   Elbow Method plot (inertia/distortion)
-   Silhouette Score evaluation to select best k
-   Cluster visualization (scatter plot)

------------------------------------------------------------------------

## 📦 Dataset

Place your dataset file here:

    data/spotify_tracks.csv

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
python src/cluster.py
```

------------------------------------------------------------------------

## 📁 Suggested Structure

    spotify-kmeans-clustering/
    ├─ src/
    │  └─ cluster.py
    ├─ data/
    │  └─ spotify_tracks.csv   # ignored by git
    ├─ requirements.txt
    └─ README.md

------------------------------------------------------------------------

## 🔮 Improvements (optional)

-   Add more numerical features (danceability, energy, tempo, etc.)
-   Try alternative clustering (GMM, DBSCAN)
-   Add PCA/TSNE for better 2D visualization
-   Save cluster labels as an output CSV

------------------------------------------------------------------------

### 3) Weather Regression Model Comparison

**Path:** `weather-regression-model-comparison/`\
**Goal:** Predict a continuous target using multiple regression models
and compare metrics.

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

## 🧰 Quick Start

Create a virtual environment, then install per-project dependencies.

``` bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS/Linux
python3 -m venv .venv
source .venv/bin/activate
```

Then go into a project folder and install:

``` bash
pip install -r requirements.txt
```

------------------------------------------------------------------------

## 👩‍💻 Author

**Duygu Öztürk**\
GitHub: https://github.com/dygozturk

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

## 👩‍💻 Author

**Duygu Öztürk**\
GitHub: https://github.com/dygozturk

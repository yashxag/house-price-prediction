# House Price Prediction

A machine learning project for predicting residential property sale prices in Ames, Iowa, using the Kaggle House Prices: Advanced Regression Techniques dataset. The notebook explores housing attributes, preprocesses mixed numerical and categorical data, tunes five regression models and combines four of them into an averaging ensemble.

![Python](https://img.shields.io/badge/Python-3.7-3776AB?logo=python&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-Regression-F7931E?logo=scikitlearn&logoColor=white)

[View notebook](house-price-data-analysis-and-prediction-model.ipynb) · [Open in Kaggle](https://www.kaggle.com/code/ashx010/house-price-data-analysis-and-prediction-model?scriptVersionId=136844244) · [Competition dataset](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data)

## Project overview

Given property characteristics such as living area, neighborhood, construction quality and year built, the objective is to predict the continuous target `SalePrice`. The project covers exploratory data analysis, feature selection, missing-value handling, outlier detection, model optimization and submission generation.

## Machine learning workflow

```mermaid
flowchart TD
    A[Housing CSV data] --> B[Exploratory data analysis]
    B --> C[Feature selection and outlier filtering]
    C --> D[Categorical encoding and KNN imputation]
    D --> E[80/20 split and feature scaling]
    E --> F[Five regressors with grid search]
    F --> G[Model comparison using R-squared]
    G --> H[Four-model averaging ensemble]
    H --> I[Submission CSV]
```

- **EDA:** Target distribution, categorical counts, box plots, numerical distributions, scatter plots and correlation heatmap.
- **Feature selection:** Drop the identifier, six columns with more than 146 missing training values and selected low-variation features.
- **Outlier handling:** Apply a three-IQR rule to numerical columns; the saved notebook identifies and removes 67 unique training rows.
- **Preprocessing:** Label-encode categorical columns, use KNNImputer with 10 neighbors and apply StandardScaler.
- **Model training:** Split processed data 80/20 with random state 1 and tune regressors with GridSearchCV using 7, 12 or 15 folds depending on the model.
- **Ensemble:** Average predictions from linear regression, random forest, XGBoost and LightGBM with equal weights.

## Model performance

The following values are recorded in the notebook's saved outputs. R² measures the proportion of target variance explained relative to a mean-prediction baseline; it is not classification accuracy.

| Model | Best mean CV R² | Holdout R² |
| --- | ---: | ---: |
| Linear regression | 0.8883 | 0.8753 |
| Decision tree | 0.7453 | 0.7610 |
| Random forest | 0.8976 | 0.8559 |
| XGBoost | 0.9070 | 0.8610 |
| LightGBM | **0.9098** | 0.8721 |
| **Averaging ensemble** | Not evaluated | **0.8832** |

LightGBM recorded the highest cross-validation R², while the four-model ensemble achieved the highest holdout R². These are historical notebook results, not freshly reproduced benchmarks.

The official Kaggle competition evaluates root mean squared error on logarithmic sale prices. The notebook instead optimizes and evaluates R² on untransformed prices; the scores above should not be interpreted as competition leaderboard results.

## Technology stack

| Area | Tools |
| --- | --- |
| Language and environment | Python (original notebook: 3.7.12), Jupyter, Kaggle |
| Data processing | pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine learning | scikit-learn, XGBoost, LightGBM |
| Optimization | GridSearchCV |

## Dataset

Download the files from the [Kaggle competition data page](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data). They are not bundled with the repository.

| File | Purpose |
| --- | --- |
| `train.csv` | 1,460 labeled records, with 79 explanatory variables, an ID and the target |
| `test.csv` | Unlabeled housing records for price prediction |
| `sample_submission.csv` | Template for the prediction output |

## Getting started

### Kaggle

Open the linked notebook or import the repository notebook into Kaggle. Attach the competition dataset and execute the cells in order.

### Local environment

```bash
git clone https://github.com/yashxag/House_Price_Data_Analysis.git
cd House_Price_Data_Analysis
python -m venv .venv
```

Activate the virtual environment (`source .venv/bin/activate` on Linux/macOS or `.venv\Scripts\activate` on Windows) and install the imported packages:

```bash
python -m pip install notebook numpy pandas matplotlib seaborn scikit-learn xgboost lightgbm
jupyter notebook house-price-data-analysis-and-prediction-model.ipynb
```

The installation command is a dependency guide, not a tested or pinned environment. Use a supported Python version and compatible library releases. Adjust the notebook's Kaggle-specific CSV paths to the local dataset locations before executing. The final cells create `submission.csv` with the ID and predicted `SalePrice`.

## Repository structure

```text
House_Price_Data_Analysis/
├── house-price-data-analysis-and-prediction-model.ipynb
└── README.md
```

## Limitations and improvements

- The project is an experimental notebook, not a deployed property valuation service.
- Categorical encoders are fitted separately on training and competition-test data, risking inconsistent category mappings. A shared training-fitted encoder with unknown-category handling would be more reliable.
- Feature selection, target-inclusive outlier filtering and KNN imputation occur before the holdout split; preprocessing and scaling should be isolated within training and cross-validation folds for more reliable estimates. Evaluate on an untouched representative holdout.
- Align model selection with the competition's log-price RMSE metric and validate the final ensemble separately.
- The random forest grid includes the legacy `max_features='auto'` option, which is unsupported by newer scikit-learn versions. Replace it with an appropriate supported value (such as `1.0`).
- Pin dependency versions and random seeds for reproducibility. Notebook outputs were inspected but not rerun for this documentation.

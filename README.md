# Traffic Demand Prediction

![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)
![Framework](https://img.shields.io/badge/Framework-Scikit--learn-orange.svg)
![Library](https://img.shields.io/badge/Library-CatBoost-blueviolet.svg)
![Library](https://img.shields.io/badge/Library-Pandas-brightgreen.svg)

This repository contains a complete, end-to-end solution for a traffic demand prediction regression task. The goal is to predict the `demand` based on various geographical, temporal, and road-related features.

## Table of Contents

- [Project Structure](#project-structure)
- [Problem Statement](#problem-statement)
- [Methodology](#methodology)
  - [1. Data Loading and EDA](#1-data-loading-and-eda)
  - [2. Preprocessing](#2-preprocessing)
  - [3. Feature Engineering](#3-feature-engineering)
  - [4. Modeling](#4-modeling)
  - [5. Evaluation](#5-evaluation)
- [Setup and Usage](#setup-and-usage)
- [Results](#results)
- [Future Work](#future-work)

## Project Structure

The repository is structured to separate source code, data, and outputs. Note that the `dataset`, `models`, and other output files are included in the `.gitignore` and will not be present in the repository. They are generated locally when you run the script.

**Repository Structure:**
```
.
├── .gitignore
├── README.md
└── train.py
```

**Generated After Running `train.py`:**
```
.
├── catboost_info/        # (CatBoost training logs)
├── dataset/              # (Must be provided by the user)
│   ├── train.csv
│   └── test.csv
├── models/
│   └── catboost_model.cbm
├── submission.csv
└── feature_importance.png
```

## Problem Statement

The objective is to build a supervised regression model to predict traffic demand.

- **Target Variable**: `demand`
- **Primary Metric**: R² Score

## Methodology

The solution is implemented in a single, modular Python script: `train.py`.

### 1. Data Loading and EDA

- The script automatically loads the `train.csv` and `test.csv` files from the `dataset/` directory.
- A comprehensive Exploratory Data Analysis (EDA) is performed and logged, covering dataset shape, missing values, data types, and statistical summaries.

### 2. Preprocessing

- **Missing Value Imputation**:
  - `Temperature`: Filled with the median value.
  - `RoadType`, `Weather`, and other categorical columns: Filled with the string "Unknown".
- **Data Type Conversion**: The `timestamp` column is converted to a proper datetime object for feature extraction.

### 3. Feature Engineering

A variety of new features are created to enhance the model's predictive power:

- **Time-Based Features**: `hour`, `minute`, `time_slot`, `rush_hour` flag.
- **Cyclic Features**: `hour_sin` and `hour_cos` to capture the cyclical nature of time.
- **Geohash Features**: Hierarchical features (`geo1`, `geo2`, `geo3`) are extracted from the `geohash`.
- **Day-Based Features**: `day_mod7` and a `weekend` flag.
- **Interaction Features**: `lanes_temperature` and `lanes_hour` are created to capture potential interactions between variables.
- **Target Encoding**: K-Fold Target Encoding is applied to high-cardinality features (`geohash`, `geo2`, `geo3`) to prevent target leakage while capturing valuable information.

### 4. Modeling

- **Model**: A `CatBoostRegressor` is used for its robustness, performance, and excellent handling of categorical features.
- **Fallback**: The script is designed to automatically fall back to `LightGBM` if CatBoost is not installed.
- **Training**: The model is trained on an 80% split of the training data, with the remaining 20% used for validation. Early stopping is employed to prevent overfitting.

### 5. Evaluation

- The model's performance is evaluated on the validation set using three metrics:
  - **R² Score**
  - **Root Mean Squared Error (RMSE)**
  - **Mean Absolute Error (MAE)**
- A feature importance plot is generated and saved as `feature_importance.png` to provide insights into the model's decision-making process.

## Setup and Usage

1.  **Clone the repository:**
    ```bash
    git clone <repository-url>
    cd <repository-name>
    ```

2.  **Create a virtual environment and install dependencies:**
    ```bash
    python -m venv .venv
    source .venv/bin/activate  # On Windows, use: .venv\Scripts\activate
    pip install pandas scikit-learn catboost lightgbm matplotlib seaborn
    ```

3.  **Place the dataset:**
    Create a `dataset` folder in the root directory and place your `train.csv` and `test.csv` files inside it.

4.  **Run the training pipeline:**
    ```bash
    python train.py
    ```

This will execute the entire pipeline: data loading, preprocessing, training, evaluation, and generation of the `submission.csv` file.

## Results

- The model achieves a strong performance on the validation set, with an **R² score of approximately 0.945**.
- The final predictions for the test set are saved in `submission.csv`.
- The trained model is saved to `models/catboost_model.cbm`.
- The top 20 most important features are visualized below:

![Feature Importance](https://i.postimg.cc/VNz964q5/feature-importance.png)

## Future Work

- **Hyperparameter Tuning**: Perform systematic hyperparameter optimization (e.g., using Optuna or Hyperopt) to further improve model performance.
- **Ensemble Methods**: Experiment with ensembling multiple models (e.g., CatBoost, LightGBM, XGBoost) to potentially increase the R² score.
- **Advanced Feature Engineering**: Explore more complex features, such as lag features or moving averages for time-series-based analysis.
- **Alternative Models**: Test other powerful gradient boosting models or deep learning architectures.

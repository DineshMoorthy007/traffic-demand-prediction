import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns
import logging
import os
import time

# --- Configuration ---
DATA_DIR = "dataset"
MODEL_DIR = "models"
TRAIN_FILE = os.path.join(DATA_DIR, "train.csv")
TEST_FILE = os.path.join(DATA_DIR, "test.csv")
SUBMISSION_FILE = "submission.csv"
MODEL_FILE = os.path.join(MODEL_DIR, "catboost_model.cbm")
FEATURE_IMPORTANCE_FILE = "feature_importance.png"
TARGET_COL = "demand"

# --- CatBoost/LightGBM Configuration ---
try:
    from catboost import CatBoostRegressor, Pool
    MODEL_CHOICE = 'catboost'
except ImportError:
    logging.warning("CatBoost not found. Falling back to LightGBM.")
    import lightgbm as lgb
    MODEL_CHOICE = 'lightgbm'
    MODEL_FILE = os.path.join(MODEL_DIR, "lightgbm_model.txt")


# --- Logging Setup ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def load_data(train_path, test_path):
    """Loads training and testing data from CSV files."""
    logging.info(f"Loading training data from {train_path}")
    train_df = pd.read_csv(train_path, index_col="Index")
    logging.info(f"Loading testing data from {test_path}")
    test_df = pd.read_csv(test_path, index_col="Index")
    return train_df, test_df

def perform_eda(df, df_name):
    """Performs and logs Exploratory Data Analysis."""
    logging.info(f"--- EDA for {df_name} dataset ---")
    logging.info(f"Shape: {df.shape}")
    logging.info(f"Missing values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
    logging.info(f"Data types:\n{df.dtypes}")
    logging.info(f"Unique values count:\n{df.nunique()}")
    logging.info(f"Feature summary:\n{df.describe(include='all')}")

def preprocess_data(df):
    """Handles missing values and basic data type conversions."""
    logging.info("Preprocessing data...")
    df = df.copy()

    # Handle missing Temperature with median
    if 'Temperature' in df.columns and df['Temperature'].isnull().any():
        temp_median = df['Temperature'].median()
        df['Temperature'] = df['Temperature'].fillna(temp_median)
        logging.info(f"Filled missing 'Temperature' with median: {temp_median}")

    # Identify categorical columns (including object/string types)
    cat_cols = df.select_dtypes(include=['object', 'category']).columns

    # Handle missing values in all categorical columns
    for col in cat_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna("Unknown")
            logging.info(f"Filled missing '{col}' with 'Unknown'")
            
    # Convert timestamp to datetime
    df['timestamp'] = pd.to_datetime(df['timestamp'], format='%H:%M')

    return df

def create_features(df):
    """Creates new features from existing ones."""
    logging.info("Creating features...")

    # Time Features
    df['hour'] = df['timestamp'].dt.hour
    df['minute'] = df['timestamp'].dt.minute
    df['time_slot'] = (df['hour'] * 60 + df['minute']) // 15  # 15-minute intervals
    df['rush_hour'] = ((df['hour'] >= 7) & (df['hour'] < 10)) | ((df['hour'] >= 16) & (df['hour'] < 19))
    
    # Cyclic Time Features
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)

    # Geohash Features
    df['geo1'] = df['geohash'].str[0]
    df['geo2'] = df['geohash'].str[:2]
    df['geo3'] = df['geohash'].str[:3]

    # Day Features
    df['day_mod7'] = df['day'] % 7
    df['weekend'] = (df['day_mod7'] >= 5).astype(int) # Assuming day 0 is Monday

    # Interaction Features
    if 'NumberofLanes' in df.columns and 'Temperature' in df.columns:
        df['lanes_temperature'] = df['NumberofLanes'].fillna(df['NumberofLanes'].median()) * df['Temperature']
    if 'NumberofLanes' in df.columns:
        df['lanes_hour'] = df['NumberofLanes'].fillna(df['NumberofLanes'].median()) * df['hour']

    return df

def target_encode(train_df, test_df, columns, target_col, n_splits=5):
    """
    Performs K-Fold target encoding to prevent target leakage.
    """
    logging.info(f"Performing K-Fold target encoding for: {columns}")
    
    # Make copies to avoid SettingWithCopyWarning
    train_df = train_df.copy()
    test_df = test_df.copy()

    for col in columns:
        new_col_name = f"{col}_target_encoded"
        train_df[new_col_name] = 0.0
        test_df[new_col_name] = 0.0
        
        # Calculate global mean for test set imputation and for folds with no data
        global_mean = train_df[target_col].mean()

        kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

        for train_index, val_index in kf.split(train_df):
            train_fold, val_fold = train_df.iloc[train_index], train_df.iloc[val_index]
            
            # Calculate means on the training fold
            means = train_fold.groupby(col)[target_col].mean()
            
            # Apply means to the validation fold
            train_df.loc[train_df.index[val_index], new_col_name] = train_df.iloc[val_index][col].map(means)

        # Fill NaNs in train set (if any category was not in some folds) with global mean
        train_df[new_col_name] = train_df[new_col_name].fillna(global_mean)

        # For the test set, use the means calculated on the full training data
        full_train_means = train_df.groupby(col)[target_col].mean()
        test_df[new_col_name] = test_df[col].map(full_train_means)
        
        # Fill NaNs in test set (if a category in test is not in train) with global mean
        test_df[new_col_name] = test_df[new_col_name].fillna(global_mean)

    return train_df, test_df


def train_model(X_train, y_train, X_val, y_val, cat_features):
    """Trains the model with specified parameters and early stopping."""
    logging.info(f"Training with {MODEL_CHOICE}...")

    if MODEL_CHOICE == 'catboost':
        model = CatBoostRegressor(
            iterations=5000,
            learning_rate=0.03,
            depth=8,
            loss_function="RMSE",
            eval_metric="R2",
            random_seed=42,
            early_stopping_rounds=300,
            verbose=500
        )
        
        train_pool = Pool(X_train, y_train, cat_features=cat_features)
        val_pool = Pool(X_val, y_val, cat_features=cat_features)

        model.fit(train_pool, eval_set=val_pool)

    else: # LightGBM
        model = lgb.LGBMRegressor(
            n_estimators=5000,
            learning_rate=0.03,
            num_leaves=2**8 - 1,
            max_depth=8,
            objective='rmse',
            metric='r2',
            random_state=42,
            n_jobs=-1,
            colsample_bytree=0.8,
            subsample=0.8
        )
        
        # LightGBM needs categorical features to be of type 'category'
        for col in cat_features:
            X_train[col] = X_train[col].astype('category')
            X_val[col] = X_val[col].astype('category')

        callbacks = [lgb.early_stopping(300, verbose=True)]
        model.fit(X_train, y_train,
                  eval_set=[(X_val, y_val)],
                  eval_metric='r2',
                  callbacks=callbacks)

    logging.info("Model training complete.")
    return model

def evaluate_model(model, X_val, y_val):
    """Evaluates the model on the validation set and logs metrics."""
    logging.info("Evaluating model...")
    preds = model.predict(X_val)
    
    r2 = r2_score(y_val, preds)
    rmse = np.sqrt(mean_squared_error(y_val, preds))
    mae = mean_absolute_error(y_val, preds)

    logging.info(f"Validation R² Score: {r2:.4f}")
    logging.info(f"Validation RMSE: {rmse:.4f}")
    logging.info(f"Validation MAE: {mae:.4f}")
    
    return r2

def plot_feature_importance(model, features, filename):
    """Plots and saves feature importance."""
    if hasattr(model, 'get_feature_importance'): # CatBoost
        importances = model.get_feature_importance()
    elif hasattr(model, 'feature_importances_'): # LightGBM/Scikit-learn
        importances = model.feature_importances_
    else:
        logging.warning("Could not determine feature importances for this model type.")
        return

    feature_importance_df = pd.DataFrame({'feature': features, 'importance': importances})
    feature_importance_df = feature_importance_df.sort_values(by='importance', ascending=False).head(20)

    logging.info("Top 20 Feature Importances:")
    logging.info(f"\n{feature_importance_df}")

    plt.figure(figsize=(12, 8))
    sns.barplot(x='importance', y='feature', data=feature_importance_df)
    plt.title('Top 20 Feature Importances')
    plt.tight_layout()
    plt.savefig(filename)
    logging.info(f"Feature importance plot saved to {filename}")

def generate_submission(model, test_processed, submission_path):
    """Generates predictions on the test set and creates a submission file."""
    logging.info("Generating submission file...")
    
    # Ensure test columns match model's expected features
    # This is a simplified check; a robust solution would store and load feature lists
    test_features = [col for col in test_processed.columns if col != TARGET_COL]
    
    predictions = model.predict(test_processed[test_features])
    
    # Ensure predictions are non-negative
    predictions[predictions < 0] = 0
    
    submission_df = pd.DataFrame({'demand': predictions}, index=test_processed.index)
    submission_df.to_csv(submission_path)
    logging.info(f"Submission file saved to {submission_path}")


def main():
    """Main function to run the end-to-end pipeline."""
    try:
        start_time = time.time()
        
        # 1. Load Data
        train_df, test_df = load_data(TRAIN_FILE, TEST_FILE)
        
        # Store test indices for submission
        test_indices = test_df.index
        
        # 2. EDA
        perform_eda(train_df, "Train")
        perform_eda(test_df, "Test")
        
        # 3. Preprocess
        train_df = preprocess_data(train_df)
        test_df = preprocess_data(test_df)
        
        # 4. Feature Engineering
        train_df = create_features(train_df)
        test_df = create_features(test_df)
        
        # 5. Target Encoding
        target_encode_cols = ['geohash', 'geo2', 'geo3']
        train_df, test_df = target_encode(train_df, test_df, target_encode_cols, TARGET_COL)
        
        # 6. Prepare for modeling
        y = train_df[TARGET_COL]
        X = train_df.drop(columns=[TARGET_COL, 'timestamp']) # Drop original timestamp
        
        # Align columns - crucial for consistent feature sets
        train_cols = X.columns
        test_df = test_df[train_cols]

        # Automatically detect categorical features
        categorical_features = X.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()
        logging.info(f"Detected categorical features: {categorical_features}")
        
        # 7. Train-Validation Split
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # 8. Train Model
        model = train_model(X_train, y_train, X_val, y_val, categorical_features)
        
        # 9. Evaluate Model
        val_r2 = evaluate_model(model, X_val, y_val)
        
        # 10. Feature Importance
        plot_feature_importance(model, X_train.columns, FEATURE_IMPORTANCE_FILE)
        
        # 11. Save Model
        if not os.path.exists(MODEL_DIR):
            os.makedirs(MODEL_DIR)
            
        if MODEL_CHOICE == 'catboost':
            model.save_model(MODEL_FILE)
        else: # LightGBM
            model.booster_.save_model(MODEL_FILE)
        logging.info(f"Model saved to {MODEL_FILE}")
        
        # 12. Generate Submission
        generate_submission(model, test_df, SUBMISSION_FILE)
        
        logging.info(f"--- Final Validation R²: {val_r2:.4f} ---")
        logging.info(f"Total execution time: {time.time() - start_time:.2f} seconds.")
    except Exception as e:
        logging.error("An error occurred during execution:", exc_info=True)

if __name__ == "__main__":
    main()

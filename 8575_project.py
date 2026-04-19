import pandas as pd
import logging
import os
import time
from tqdm import tqdm
import numpy as np
from sqlalchemy import create_engine
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, precision_score, confusion_matrix
from dotenv import load_dotenv

load_dotenv()
env_driver = os.getenv("DRIVER")
env_host = os.getenv("HOST")
params = f"DRIVER={{{env_driver}}};SERVER={env_host};DATABASE=EDB2Warehouse;Trusted_Connection=yes"

#Config logging to show timestamps
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def prepare_warehouse_data(connection_string):
    logging.info("Initializing SQLAlchemy engine...")
    engine = create_engine(connection_string)
    
    logging.info("Executing SQL fetch from EDB2Warehouse.v_ML_Training_Data...")
    df = pd.read_sql("SELECT * FROM v_ML_Training_Data", engine)
    logging.info(f"Successfully loaded {len(df):,} rows.")

    #Replace NaN missing values
    df.fillna(0, inplace=True)

    #Set target class
    df['Win'] = (df['Target_Rank'] == 1).astype(int)

    logging.info("Performing One-Hot Encoding and feature scaling...")
    numeric_features = ['Distance', 'Futan', 'Umaban', 'BaTaijyu', 'ZogenSa']
    categorical_features = ['TrackCode', 'GradeCode']
    
    X = pd.get_dummies(df[numeric_features + categorical_features], columns=categorical_features)
    y = df['Win']
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    logging.info("Splitting data into Training and Testing sets...")
    return train_test_split(X_scaled, y, test_size=0.2, random_state=42), X.columns

def train_logistic_regression(X_train, y_train, feature_names):
    logging.info("Starting Logistic Regression training...")
    model = LogisticRegression(
        max_iter=1000, 
        class_weight='balanced',
        solver='liblinear')
    model.fit(X_train, y_train)
    logging.info("Logistic Regression training complete.")
    
    importance = pd.DataFrame({
        'Feature': feature_names,
        'Importance': model.coef_[0]
    }).sort_values(by='Importance', ascending=False)
    
    print("\n--- Top Predictors ---")
    print(importance.head(3))
    return model

def train_random_forest(X_train, y_train, feature_names):
    logging.info("Initializing Random Forest training pipeline...")
    
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_leaf=5,
        class_weight='balanced_subsample',
        bootstrap=True,
        n_jobs=-1,           #More jobs, faster training
        random_state=42,     #Ensure reproducible results
        verbose=1            #Show progress updates
    )

    logging.info(f"Fitting model on {X_train.shape[0]} samples with {X_train.shape[1]} features...")
    
    start_time = time.time()
    model.fit(X_train, y_train)
    duration = time.time() - start_time
    
    logging.info(f"Random Forest training complete in {duration:.2f} seconds.")

    importances = model.feature_importances_
    feat_importances = pd.Series(importances, index=feature_names)

    print("\nTop 10 Most Important Features:")
    print(feat_importances.sort_values(ascending=False).head(10))
    
    return model

def evaluate_logistic_regression(model, X_test, y_test, threshold=0.50):
    logging.info("--- Evaluating Logistic Regression ---")
    
    #If multiple entries cross threshold, pick the highest one
    probs = model.predict_proba(X_test)[:, 1]

    #Make array of T/F based on probabilities and provided threshold
    preds = (probs >= threshold).astype(int)
    
    precision = precision_score(y_test, preds, zero_division=0)
    cm = confusion_matrix(y_test, preds)
    
    print(f"Threshold: {threshold}")
    print(f"Total 'Win' Predictions: {sum(preds)}")
    print(f"Precision Score: {precision:.4f}")
    print("\nConfusion Matrix:")
    print(f"True Losers: {cm[0][0]} | False Winners: {cm[0][1]}")
    print(f"False Losers: {cm[1][0]} | True Winners: {cm[1][1]}")
    print("\nDetailed Report:")
    print(classification_report(y_test, preds, zero_division=0))

def evaluate_random_forest(model, X_test, y_test):
    logging.info("--- Evaluating Random Forest ---")
    
    preds = model.predict(X_test)
    
    precision = precision_score(y_test, preds, zero_division=0)
    cm = confusion_matrix(y_test, preds)
    
    print(f"Total 'Win' Predictions: {sum(preds)}")
    print(f"Precision Score: {precision:.4f}")
    print("\nConfusion Matrix:")
    print(f"True Losers: {cm[0][0]} | False Winners: {cm[0][1]}")
    print(f"False Losers: {cm[1][0]} | True Winners: {cm[1][1]}")
    
    print("\nDetailed Report:")
    print(classification_report(y_test, preds, zero_division=0))


def run_model_comparison():
    conn_str = f"mssql+pyodbc:///?odbc_connect={params}"

    #prep data
    try:
        (X_train, X_test, y_train, y_test), feat_cols = prepare_warehouse_data(conn_str)
    except Exception as e:
        print(f"Error during data load: {e}")
        return

    #logreg
    log_model = train_logistic_regression(X_train, y_train, feat_cols)
    
    #random forest
    rf_model = train_random_forest(X_train, y_train, feat_cols)

    #eval
    print("\n" + "="*50)
    print("Evaluation Results")
    print("="*50)

    evaluate_logistic_regression(log_model, X_test, y_test, threshold=0.55)
    evaluate_random_forest(rf_model, X_test, y_test)


if __name__ == "__main__":
    run_model_comparison()
import pandas as pd
import logging
import os
import time
from sklearn.compose import ColumnTransformer
from tqdm import tqdm
import numpy as np
from sqlalchemy import create_engine
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, log_loss, roc_auc_score, precision_score, confusion_matrix
from dotenv import load_dotenv
from model_exporter import CommonModelExporter
from stats_exporter import ExperimentLogger

def createEngine():
    load_dotenv()
    env_driver = os.getenv("DRIVER")
    env_host = os.getenv("HOST")
    env_warehouse = os.getenv("WAREHOUSE_DB")
    params = f"DRIVER={{{env_driver}}};SERVER={env_host};DATABASE={env_warehouse};Trusted_Connection=yes"

    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    logging.info("Initializing SQLAlchemy engine...")
    conn_str = f"mssql+pyodbc:///?odbc_connect={params}"
    engine = create_engine(conn_str)
    return engine

def merge_dim(engine):
    df_fact = pd.read_sql("SELECT * FROM v_ML_Training_Data where Data_Usage_Type like 'TRAIN'", engine)
    df_dim_horse = pd.read_sql("SELECT * FROM Dim_Horse", engine)
    df_dim_race = pd.read_sql("SELECT * FROM Dim_Race", engine)

    df_flat = (
        df_fact
        .merge(df_dim_horse, on="Horse_SK", how="left", suffixes=("", "_horse"))
        .merge(df_dim_race, on="Race_SK", how="left", suffixes=("", "_race"))
    )

    df_flat.fillna(0, inplace=True)

    df_flat['Win'] = (df_flat['KakuteiJyuni'] == 1).astype(int)

    train_df, test_df = train_test_split(
        df_flat, test_size=0.2, random_state=42
    )
    return train_df, test_df

def compute_parent_performance_features(df_train, df_test, m=10):
    """
    Computes smoothed offspring performance statistics for Sires and Dams
    strictly using training data.
    """
    global_win_rate = df_train['Win'].mean()
    
    #Aggregate Offspring Performance for Sires
    sire_stats = df_train.groupby('Sire_KettoNum').agg(
        Sire_Wins=('Win', 'sum'),
        Sire_Starts=('Win', 'count')
    ).reset_index()
    
    #Apply m-estimate smoothing
    sire_stats['Sire_Win_Rate_Smoothed'] = (
        sire_stats['Sire_Wins'] + (m * global_win_rate)
    ) / (sire_stats['Sire_Starts'] + m)
    
    #Aggregate Offspring Performance for Dams
    dam_stats = df_train.groupby('Dam_KettoNum').agg(
        Dam_Wins=('Win', 'sum'),
        Dam_Starts=('Win', 'count')
    ).reset_index()
    
    dam_stats['Dam_Win_Rate_Smoothed'] = (
        dam_stats['Dam_Wins'] + (m * global_win_rate)
    ) / (dam_stats['Dam_Starts'] + m)

    #Map Sire stats to the active runner's Sire
    df_train = df_train.merge(
        sire_stats[['Sire_KettoNum', 'Sire_Starts', 'Sire_Win_Rate_Smoothed']], 
        on='Sire_KettoNum', 
        how='left'
    )
    #Map Dam stats to the active runner's Dam
    df_train = df_train.merge(
        dam_stats[['Dam_KettoNum', 'Dam_Starts', 'Dam_Win_Rate_Smoothed']], 
        on='Dam_KettoNum', 
        how='left'
    )


    df_test = df_test.merge(
        sire_stats[['Sire_KettoNum', 'Sire_Starts', 'Sire_Win_Rate_Smoothed']], 
        on='Sire_KettoNum', 
        how='left'
    )
    df_test = df_test.merge(
        dam_stats[['Dam_KettoNum', 'Dam_Starts', 'Dam_Win_Rate_Smoothed']], 
        on='Dam_KettoNum', 
        how='left'
    )

    #Fill unobserved parents (first-crop sires or new broodmares) with defaults
    df_train['Sire_Win_Rate_Smoothed'] = df_train['Sire_Win_Rate_Smoothed'].fillna(global_win_rate)
    df_train['Dam_Win_Rate_Smoothed'] = df_train['Dam_Win_Rate_Smoothed'].fillna(global_win_rate)
    df_train['Sire_Starts'] = df_train['Sire_Starts'].fillna(0)
    df_train['Dam_Starts'] = df_train['Dam_Starts'].fillna(0)

    df_test['Sire_Win_Rate_Smoothed'] = df_test['Sire_Win_Rate_Smoothed'].fillna(global_win_rate)
    df_test['Dam_Win_Rate_Smoothed'] = df_test['Dam_Win_Rate_Smoothed'].fillna(global_win_rate)
    df_test['Sire_Starts'] = df_test['Sire_Starts'].fillna(0)
    df_test['Dam_Starts'] = df_test['Dam_Starts'].fillna(0)
    return df_train, df_test

def train(df_train, df_test):
    logging.info("Performing One-Hot Encoding and feature scaling...")
    numeric_features = [
        'Distance', 'Futan', 'Umaban', 
        'BaTaijyu', 'ZogenSa', 'Ninki', 
        'Sire_Starts', 'Sire_Win_Rate_Smoothed',
        'Dam_Starts','Dam_Win_Rate_Smoothed'
    ]
    exclude_cols = [
        'Horse_SK', 'Race_SK', 'Sire_KettoNum', 'Dam_KettoNum',
        'Bamei', 'BirthDate', 'KettoNum', 'RaceName', 'Data_Usage_Type', 
        'Win', 'KakuteiJyuni', 'Time_Seconds'
    ]

    all_columns = df_train.columns.tolist()
    categorical_features = [
        col for col in all_columns 
        if col not in numeric_features and col not in exclude_cols
    ]

    y_train = df_train["Win"].values
    y_test = df_test["Win"].values

    # Select only specified feature sets (automatically drops exclude_cols)
    feature_cols = numeric_features + categorical_features

    X_train = df_train[feature_cols].copy()
    X_test = df_test[feature_cols].copy()

    logging.info("Building ColumnTransformer for numeric scaling & OHE...")

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True),
                categorical_features,
            ),
        ]
    )

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    logging.info("Training Logistic Regression model...")

    model = LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=42
    )
    model.fit(X_train_processed, y_train)
    
    onnx_filename = 'exp_01_logreg'
    CommonModelExporter.export(
        model=model,
        num_features=X_train.shape[1],
        name=f"{onnx_filename}",
        model_type="sklearn"
    )

    exp_logger = ExperimentLogger()
    y_proba = model.predict_proba(X_test_processed)[:, 1]
    test_auc = roc_auc_score(y_test, y_proba)
    test_loss = log_loss(y_test, y_proba)

    exp_logger.log_experiment(
        experiment_name=f"{onnx_filename}_stats",
        model_type="LogisticRegression",
        num_features=X_test_processed.shape[1],
        roc_auc=test_auc,
        log_loss=test_loss,
        onnx_path=onnx_filename,
        notes="Baseline with smoothed sire/dam win rates and standardized numeric features",
    )
        

if __name__ == "__main__":
    engine = createEngine()
    df_train, df_test = merge_dim(engine)
    df_train, df_test = compute_parent_performance_features(df_train, df_test)
    train(df_train, df_test)
    
    

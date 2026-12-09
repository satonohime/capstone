import csv
from datetime import datetime
import json
import os
from typing import Any, Dict, Optional
from dotenv import load_dotenv

class ExperimentLogger:
  def __init__(self):
    load_dotenv()
    self.csv_path = f'{os.getenv("STATS_EXPORT_PATH")}/experiments.csv'
    self._initialize_csv()

  def _initialize_csv(self):
    """Creates the CSV file with headers if it doesn't already exist."""
    headers = [
        'timestamp',
        'experiment_name',
        'model_type',
        'num_features',
        'test_roc_auc',
        'test_log_loss',
        'onnx_path',
        'notes',
    ]
    if not os.path.exists(self.csv_path):
      with open(self.csv_path, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(headers)

  def log_experiment(
      self,
      experiment_name: str,
      model_type: str,
      num_features: int,
      roc_auc: float,
      log_loss: float = None,
      onnx_path: str = '',
      notes: str = '',
  ):
    """Appends a new experiment run to the log CSV."""
    row = [
        datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        experiment_name,
        model_type,
        num_features,
        round(roc_auc, 4),
        round(log_loss, 4) if log_loss is not None else '',
        onnx_path,
        notes,
    ]

    with open(self.csv_path, mode='a', newline='') as f:
      writer = csv.writer(f)
      writer.writerow(row)

    print(f"Logged experiment '{experiment_name}'")

"""
usage:

logger = ExperimentLogger()

logger.log_experiment(
    experiment_name='lgb_lambdarank_baseline',
    model_type='LightGBM',
    objective='lambdarank',
    train_date_range='2018-01-01 to 2023-12-31',
    test_date_range='2024-01-01 to 2024-12-31',
    num_features=24,
    ndcg_3=0.7421,
    top1_accuracy=0.3150,  # 31.5% of top picks won
    top3_hit_rate=0.6420,  # 64.2% of top picks finished in top 3
    margin_mae_sec=0.4820,  # Average 0.48s error on margin
    best_iteration=320,
    hyperparameters={
        'learning_rate': 0.05,
        'num_leaves': 31,
        'ndcg_eval_at': [1, 3, 5],
    },
    onnx_path='models/lgb_rank_v1.onnx',
    notes='Added 4-way kyakusitu historical distribution features',
)
"""
class TreeExperimentLogger:

  def __init__(self):
    load_dotenv()
    export_dir = os.getenv('STATS_EXPORT_PATH', '.')
    self.csv_path = os.path.join(export_dir, 'tree_experiments.csv')
    self._initialize_csv()

  def _initialize_csv(self):
    """Creates the CSV file with headers if it doesn't already exist."""
    headers = [
        'timestamp',
        'experiment_name',
        'model_type',
        'objective',  # e.g., 'lambdarank', 'binary', 'regression'
        'train_date_range',
        'test_date_range',
        'num_features',
        # Ranking Quality
        'test_ndcg_3',
        'test_top1_accuracy',
        'test_top3_hit_rate',
        # Classification / Calibration
        'test_roc_auc',
        'test_log_loss',
        # Continuous Margin / Time Error
        'test_margin_mae_sec',
        # Artifacts & Metadata
        'best_iteration',
        'hyperparameters',
        'onnx_path',
        'notes',
    ]
    if not os.path.exists(self.csv_path):
      os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
      with open(self.csv_path, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(headers)

  def log_experiment(
      self,
      experiment_name: str,
      model_type: str,
      objective: str,
      num_features: int,
      train_date_range: str = '',
      test_date_range: str = '',
      ndcg_3: Optional[float] = None,
      top1_accuracy: Optional[float] = None,
      top3_hit_rate: Optional[float] = None,
      roc_auc: Optional[float] = None,
      log_loss: Optional[float] = None,
      margin_mae_sec: Optional[float] = None,
      best_iteration: Optional[int] = None,
      hyperparameters: Optional[Dict[str, Any]] = None,
      onnx_path: str = '',
      notes: str = '',
  ):
    """Appends a new experiment run to the log CSV."""
    row = [
        datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        experiment_name,
        model_type,
        objective,
        train_date_range,
        test_date_range,
        num_features,
        round(ndcg_3, 4) if ndcg_3 is not None else '',
        round(top1_accuracy, 4) if top1_accuracy is not None else '',
        round(top3_hit_rate, 4) if top3_hit_rate is not None else '',
        round(roc_auc, 4) if roc_auc is not None else '',
        round(log_loss, 4) if log_loss is not None else '',
        round(margin_mae_sec, 4) if margin_mae_sec is not None else '',
        best_iteration if best_iteration is not None else '',
        json.dumps(hyperparameters) if hyperparameters else '',
        onnx_path,
        notes,
    ]

    with open(self.csv_path, mode='a', newline='', encoding='utf-8') as f:
      writer = csv.writer(f)
      writer.writerow(row)

    print(f"Logged experiment '{experiment_name}' to {self.csv_path}")
import csv
from datetime import datetime
import os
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
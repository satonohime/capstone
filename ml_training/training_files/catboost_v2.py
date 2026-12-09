import os
import sys

# Ensure training_utils.py is importable from parent directory or ML_TRAINING_DIR
_PARENT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for _p in (_PARENT_DIR, os.getenv("ML_TRAINING_DIR")):
  if _p and os.path.exists(os.path.join(_p, "training_utils.py")):
    if _p not in sys.path:
      sys.path.insert(0, _p)
    break

from catboost import CatBoostClassifier
import torch
from training_utils import (
    build_oof_dataframe,
    compute_race_metrics,
    detect_feature_set_from_parquet,
    get_feature_columns,
    load_and_split_dataset,
    race_normalize_scores,
    run_cli_training,
    save_model_artifacts,
)

MODEL_LABEL = "CatBoost"
MODEL_PREFIX = "catboost"


def train_single_parquet(parquet_path: str, training_dir: str, args):
  use_gpu = torch.cuda.is_available()
  print(f"[CatBoost] Training on {'GPU' if use_gpu else 'CPU'}")

  feature_set = (
      detect_feature_set_from_parquet(parquet_path)
      if args.feature_set == "auto"
      else args.feature_set
  )
  feature_cols = get_feature_columns(feature_set)

  base_name = f"{MODEL_PREFIX}_{feature_set}_{args.train_start}_{args.val_year}"
  model_name = f"{base_name}_{args.suffix}" if args.suffix else base_name

  train_df, val_df, _ = load_and_split_dataset(
      parquet_path,
      feature_cols,
      train_start_year=args.train_start,
      val_year=args.val_year,
  )
  if train_df.empty or val_df.empty:
    raise ValueError(
        f"Empty split for '{parquet_path}' "
        f"(train_rows={len(train_df)}, val_rows={len(val_df)}, val_year={args.val_year})."
    )

  model = CatBoostClassifier(
      iterations=2500,
      learning_rate=0.03,
      depth=6,
      l2_leaf_reg=5.0,
      loss_function="Logloss",
      eval_metric="Logloss",
      task_type="GPU" if use_gpu else "CPU",
      random_seed=42,
      early_stopping_rounds=100,
      verbose=200,
  )

  model.fit(
      train_df[feature_cols],
      train_df["Label_Win"],
      eval_set=(val_df[feature_cols], val_df["Label_Win"]),
      use_best_model=True,
  )

  raw_val_probs = model.predict_proba(val_df[feature_cols])[:, 1]
  race_val_probs = race_normalize_scores(val_df, raw_val_probs, is_logit=False)
  val_metrics = compute_race_metrics(val_df, race_val_probs)
  oof_df = build_oof_dataframe(val_df, raw_val_probs, race_val_probs)

  importances = model.get_feature_importance()
  gain_map = dict(zip(feature_cols, [float(v) for v in importances]))
  split_map = {col: 0 for col in feature_cols}

  sample_input = val_df[feature_cols].iloc[:5].to_numpy(dtype="float32")

  save_model_artifacts(
      training_dir=training_dir,
      model_name=model_name,
      model_type="catboost",
      feature_cols=feature_cols,
      importances_gain=gain_map,
      importances_split=split_map,
      val_metrics=val_metrics,
      oof_df=oof_df,
      fitted_model=model,
      sample_input=sample_input,
      extra_meta={
          "feature_set": feature_set,
          "train_start": int(args.train_start),
          "val_year": int(args.val_year),
      },
  )


if __name__ == "__main__":
  run_cli_training(MODEL_LABEL, train_single_parquet)
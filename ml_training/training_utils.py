from datetime import datetime, timezone
import argparse
import glob
import hashlib
import os
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

from dotenv import load_dotenv
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import minimize_scalar
from sklearn.metrics import log_loss, ndcg_score

# Force UTF-8 on Windows consoles/subprocesses to avoid UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Ensure ml_training and project root are on sys.path for CommonModelExporter
_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, ".."))
for _p in (_CURRENT_DIR, _PROJECT_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from exporters.model_exporter import CommonModelExporter
except ModuleNotFoundError:
    try:
        from model_exporter import CommonModelExporter
    except ModuleNotFoundError:
        from ml_training.exporters.model_exporter import CommonModelExporter

load_dotenv()

BASE_FUNDAMENTAL_FEATURES = [
    #"Gate_No",
    "Bracket_No",
    "Assigned_Weight_kg",
    "Body_Weight_kg",
    "Body_Weight_Delta_kg",
    #"Weight_Burden_Ratio",
    "Days_Since_Last_Race",
    "Career_Starts",
    "Career_Win_Rate",
    "Career_Top3_Rate",
    "L3_Avg_Rank",
    "L3_Avg_Margin_Sec",
    "L3_Avg_Last3F",
    "L3_Avg_First_Corner_Pos_Pct",
    "Surface_Win_Rate",
    "Surface_Top3_Rate",
    "Distance_Win_Rate",
    "Hist_Nige_Rate",
    "Hist_Senko_Rate",
    "Hist_Sashi_Rate",
    "Hist_Oikomi_Rate",
    "Is_Jockey_Switch",
    #"Jockey_90D_Win_Rate",
    "Jockey_90D_Top3_Rate",
]

PEDIGREE_FEATURES = [
    "Sire_3Y_Starts",
    "Sire_3Y_Win_Rate",
    "Sire_3Y_Top3_Rate",
    "Sire_Surface_Top3_Rate",
    "Sire_DistCat_Top3_Rate",
    "BMS_3Y_Top3_Rate",
    "BMS_Surface_Top3_Rate",
    "Dam_Own_Career_Starts",
    "Dam_Own_Win_Rate",
]

MARKET_FEATURES = [
    "DM_Time_Seconds",
    "DM_Jyuni",
    "Market_Implied_Prob",
    "Market_Prob_vs_Uniform",
    "Ninki_Pct",
    "Log_Odds_Ratio_To_Fav",
    "Log_Odds_Step_From_Prev_Rank",
    "Race_Market_HHI",
]

STYLE_FEATURE = ["Dominant_Running_Style"]

FEATURE_SETS = {
    "no_market": BASE_FUNDAMENTAL_FEATURES + STYLE_FEATURE,
    "no_market_pedigree": (
        BASE_FUNDAMENTAL_FEATURES + PEDIGREE_FEATURES + STYLE_FEATURE
    ),
    "standard": BASE_FUNDAMENTAL_FEATURES + MARKET_FEATURES + STYLE_FEATURE,
    "market_pedigree": (
        BASE_FUNDAMENTAL_FEATURES
        + PEDIGREE_FEATURES
        + MARKET_FEATURES
        + STYLE_FEATURE
    ),
}

STRICTLY_POSITIVE_FEATURES = [
    "Odds",
    "Ninki",
    "DM_Time_Seconds",
    "DM_Jyuni",
    "Assigned_Weight_kg",
    "Body_Weight_kg",
    "L3_Avg_Rank",
    "L3_Avg_Last3F",
    "Days_Since_Last_Race",
]


def _get_env_dir(var_name: str) -> str:
    val = os.getenv(var_name)
    if not val:
        raise EnvironmentError(f"Environment variable '{var_name}' is not set.")
    return val


def get_training_dir() -> str:
    """Directory for OOF predictions and auxiliary training outputs."""
    return _get_env_dir("ML_TRAINING_DIR")


def get_training_files_dir() -> str:
    """Directory containing the train_*.py scripts."""
    return _get_env_dir("TRAINING_FILES_DIR")


def get_parquet_dir() -> str:
    """Directory containing input feature .parquet datasets."""
    return _get_env_dir("PARQUET_DIR")


def get_sidecar_dir() -> str:
    """Directory where CommonModelExporter writes *.meta.json files."""
    return _get_env_dir("SIDECAR_DIR")


def get_stats_dir() -> str:
    """Directory where evaluation CSVs are exported."""
    return _get_env_dir("STATS_EXPORT_PATH")


def get_experiment_log_path() -> str:
    """Returns path to the experiment log CSV file."""
    return os.path.join(get_stats_dir(), "evaluations.csv")


def upsert_experiment_log(records: List[Dict[str, Any]]) -> str:
    """Appends or updates evaluation records in the experiment CSV log."""
    if not records:
        return get_experiment_log_path()

    log_path = get_experiment_log_path()
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)

    new_df = pd.DataFrame(records)
    if os.path.exists(log_path):
        try:
            existing_df = pd.read_csv(log_path)
            combined_df = pd.concat([existing_df, new_df], ignore_index=True)
        except Exception:
            combined_df = new_df
    else:
        combined_df = new_df

    dedup_cols = [
        c
        for c in ["Model_Name", "Eval_Dataset", "Eval_Year"]
        if c in combined_df.columns
    ]
    if dedup_cols:
        combined_df = combined_df.drop_duplicates(subset=dedup_cols, keep="last")

    temp_path = f"{log_path}.tmp"
    combined_df.to_csv(temp_path, index=False)
    os.replace(temp_path, log_path)
    return log_path


def get_feature_columns(feature_set_name: str) -> list[str]:
    if feature_set_name not in FEATURE_SETS:
        raise ValueError(
            f"Unknown feature set '{feature_set_name}'. Choose from: "
            f"{list(FEATURE_SETS.keys())}"
        )
    return list(FEATURE_SETS[feature_set_name])


def list_available_parquets(parquet_dir: Optional[str] = None) -> list[str]:
    """Returns sorted feature .parquet filenames in PARQUET_DIR (excluding OOF outputs)."""
    target_dir = parquet_dir or get_parquet_dir()
    if not os.path.exists(target_dir):
        return []
    return sorted([
        fname
        for fname in os.listdir(target_dir)
        if fname.endswith(".parquet") and not fname.endswith("_oof.parquet")
    ])


def list_training_files(training_files_dir: Optional[str] = None) -> list[str]:
    """Returns sorted .py training script filenames in TRAINING_FILES_DIR."""
    target_dir = training_files_dir or get_training_files_dir()
    if not os.path.exists(target_dir):
        return []
    return sorted([
        fname
        for fname in os.listdir(target_dir)
        if fname.endswith(".py") and fname != "__init__.py"
    ])


def resolve_parquet_paths(
    parquet_args: list[str], parquet_dir: Optional[str] = None
) -> list[str]:
    """Resolves filenames, relative paths, and wildcard globs against PARQUET_DIR."""
    base_dir = parquet_dir or get_parquet_dir()
    resolved = []
    for item in parquet_args:
        pattern = item if os.path.isabs(item) else os.path.join(base_dir, item)
        matches = sorted(glob.glob(pattern))
        if matches:
            resolved.extend(matches)
        elif os.path.exists(pattern):
            resolved.append(pattern)
        else:
            raise FileNotFoundError(f"Parquet file not found: {pattern}")
    return list(dict.fromkeys(resolved))


def detect_feature_set_from_parquet(parquet_path: str) -> str:
    """Inspects Parquet schema columns to automatically select the matching feature set."""
    schema_cols = set(pq.read_schema(parquet_path).names)
    has_market = {"DM_Time_Seconds", "DM_Jyuni"}.issubset(schema_cols) and (
        {"Odds", "Ninki"}.issubset(schema_cols)
        or "Market_Implied_Prob" in schema_cols
    )
    has_pedigree = {"Sire_3Y_Top3_Rate", "BMS_3Y_Top3_Rate"}.issubset(
        schema_cols
    )

    if has_market and has_pedigree:
        return "market_pedigree"
    if has_market:
        return "standard"
    if has_pedigree:
        return "no_market_pedigree"
    return "no_market"


def add_normalized_market_features(df: pd.DataFrame) -> pd.DataFrame:
    """Computes takeout-adjusted market probabilities, field-normalized Ninki, and tier-gap features."""
    if "Odds" not in df.columns:
        return df

    df = df.copy()
    sort_cols = (
        ["Race_SK", "Ninki", "Odds", "Gate_No"]
        if "Ninki" in df.columns
        else ["Race_SK", "Odds", "Gate_No"]
    )
    df = df.sort_values(sort_cols).reset_index(drop=True)

    odds_num = pd.to_numeric(df["Odds"], errors="coerce")
    valid_odds = odds_num.where(odds_num >= 1.0)
    raw_imp = 1.0 / valid_odds

    # 1. Takeout-normalized market probability
    race_imp_sum = raw_imp.groupby(df["Race_SK"]).transform("sum")
    df["Market_Implied_Prob"] = (raw_imp / race_imp_sum).astype("float32")

    # 2. Field-size adjusted market share & normalized Ninki percentile
    field_size = df.groupby("Race_SK")["Gate_No"].transform("count")
    df["Market_Prob_vs_Uniform"] = (
        df["Market_Implied_Prob"] * field_size
    ).astype("float32")

    if "Ninki" in df.columns:
        ninki_num = pd.to_numeric(df["Ninki"], errors="coerce")
    else:
        ninki_num = valid_odds.groupby(df["Race_SK"]).rank(
            method="min", ascending=True
        )
    valid_ninki = ninki_num.where(ninki_num >= 1.0)
    df["Ninki_Pct"] = (
        (valid_ninki - 1.0) / (field_size - 1.0).clip(lower=1)
    ).astype("float32")

    # 3. Odds relative to race favorite & step-jump from the horse one rank more popular
    fav_odds = valid_odds.groupby(df["Race_SK"]).transform("min")
    df["Log_Odds_Ratio_To_Fav"] = np.log(
        (valid_odds / fav_odds).clip(lower=1.0)
    ).astype("float32")

    prev_rank_odds = valid_odds.groupby(df["Race_SK"]).shift(1)
    df["Log_Odds_Step_From_Prev_Rank"] = (
        np.log((valid_odds / prev_rank_odds).clip(lower=1.0))
        .fillna(0.0)
        .astype("float32")
    )

    # 4. Race-level market concentration (HHI)
    sq_prob = df["Market_Implied_Prob"] ** 2
    df["Race_Market_HHI"] = (
        sq_prob.groupby(df["Race_SK"]).transform("sum").astype("float32")
    )

    return df.sort_values(["Race_SK", "Gate_No"]).reset_index(drop=True)


def sanitize_feature_dataframe(
    df: pd.DataFrame, feature_cols: list[str]
) -> pd.DataFrame:
    """Replaces impossible <= 0 sentinel values with NaN, derives normalized market features, and filters invalid races."""
    df = df.copy()

    # 1. Drop scratched/aborted runners if Target_Finish_Rank is present and <= 0
    if "Target_Finish_Rank" in df.columns:
        df["Target_Finish_Rank"] = pd.to_numeric(
            df["Target_Finish_Rank"], errors="coerce"
        )
        df = df[df["Target_Finish_Rank"] > 0].copy()

    # 2. Replace <= 0 sentinel values on strictly positive features with NaN
    for col in STRICTLY_POSITIVE_FEATURES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            min_valid = (
                1.0
                if col in {"Odds", "Ninki", "DM_Jyuni", "L3_Avg_Rank"}
                else 0.001
            )
            df.loc[df[col] < min_valid, col] = np.nan

    # 3. Drop incomplete/corrupted Race_SK groups with fewer than 5 runners or no winner
    if "Race_SK" in df.columns and "Label_Win" in df.columns:
        df["Label_Win"] = (
            pd.to_numeric(df["Label_Win"], errors="coerce")
            .fillna(0)
            .astype("int32")
        )
        race_counts = df.groupby("Race_SK")["Label_Win"].transform("count")
        race_winners = df.groupby("Race_SK")["Label_Win"].transform("sum")
        df = df[(race_counts >= 5) & (race_winners >= 1)].copy()

    # 4. Derive normalized market features on clean, complete race fields if requested
    if any(c in feature_cols for c in MARKET_FEATURES) and "Odds" in df.columns:
        df = add_normalized_market_features(df)

    # 5. Coerce requested feature columns to float32
    for col in feature_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")

    return df


def assign_race_folds(
    df: pd.DataFrame, n_folds: int = 5, seed: int = 42
) -> np.ndarray:
    """Deterministically assigns Race_SK groups to 0..n_folds-1 so all models share identical CV folds."""
    if "Race_SK" not in df.columns:
        raise ValueError(
            "DataFrame must contain 'Race_SK' to assign grouped race folds."
        )

    def _hash_race(race_sk: Any) -> int:
        digest = hashlib.blake2b(
            f"{seed}:{race_sk}".encode("utf-8"), digest_size=8
        ).digest()
        return int.from_bytes(digest, "little") % n_folds

    unique_races = df["Race_SK"].unique()
    race_to_fold = {r: _hash_race(r) for r in unique_races}
    return df["Race_SK"].map(race_to_fold).to_numpy(dtype=np.int32)


def load_and_split_dataset(
    parquet_path: str,
    feature_cols: list[str],
    train_start_year: int = 2016,
    val_year: int = 2025,
    holdout_year: int = 2026,
):
    """Loads Parquet features, sanitizes 0-sentinels/scratches, and splits chronologically."""
    df = pd.read_parquet(parquet_path)
    df = sanitize_feature_dataframe(df, feature_cols)

    df["Label_Win"] = df["Label_Win"].astype("int32")
    df["Label_Top3"] = (
        pd.to_numeric(df["Label_Top3"], errors="coerce")
        .fillna(0)
        .astype("int32")
    )

    train_df = (
        df[(df["Race_Year"] >= train_start_year) & (df["Race_Year"] < val_year)]
        .sort_values(["Race_SK", "Gate_No"])
        .reset_index(drop=True)
    )
    val_df = (
        df[df["Race_Year"] == val_year]
        .sort_values(["Race_SK", "Gate_No"])
        .reset_index(drop=True)
    )
    holdout_df = (
        df[df["Race_Year"] >= holdout_year]
        .sort_values(["Race_SK", "Gate_No"])
        .reset_index(drop=True)
    )

    return train_df, val_df, holdout_df


def race_normalize_scores(
    df_meta: pd.DataFrame, scores: np.ndarray, is_logit: bool = False
) -> np.ndarray:
    """Converts raw logits or pointwise probabilities into per-race probabilities summing to 1.0."""
    tmp = df_meta[["Race_SK"]].copy()
    tmp["score"] = np.asarray(scores, dtype=np.float64)

    if is_logit:
        clipped_logits = np.clip(tmp["score"], -15.0, 15.0)
        max_s = clipped_logits.groupby(tmp["Race_SK"]).transform("max")
        exp_s = np.exp(clipped_logits - max_s)
        return (
            exp_s / exp_s.groupby(tmp["Race_SK"]).transform("sum")
        ).to_numpy(dtype=np.float32)

    p = np.clip(tmp["score"], 1e-3, 1.0 - 1e-4)
    return (p / p.groupby(tmp["Race_SK"]).transform("sum")).to_numpy(
        dtype=np.float32
    )


def fit_temperature_scaler(
    df_meta: pd.DataFrame,
    race_probs: np.ndarray,
    bounds: Tuple[float, float] = (0.25, 4.0),
) -> float:
    """Fits a scalar temperature T minimizing race-normalized log-loss on OOF predictions."""
    y_win = df_meta["Label_Win"].to_numpy(dtype=np.int32)
    log_p = np.log(np.clip(np.asarray(race_probs, dtype=np.float64), 1e-7, 1.0))

    def _loss_fn(temp: float) -> float:
        scaled_probs = race_normalize_scores(
            df_meta, log_p / float(temp), is_logit=True
        )
        return float(
            log_loss(
                y_win,
                np.clip(scaled_probs.astype(np.float64), 1e-7, 1.0 - 1e-7),
            )
        )

    res = minimize_scalar(_loss_fn, bounds=bounds, method="bounded")
    return round(float(res.x), 5)


def align_oof_predictions(
    oof_paths_by_model: Dict[str, str],
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Inner-joins multiple model OOF Parquet files on (Race_SK, Gate_No) for ensembling."""
    if not oof_paths_by_model:
        raise ValueError("oof_paths_by_model cannot be empty.")

    meta_cols = [
        "Race_SK",
        "Race_Year",
        "Gate_No",
        "Label_Win",
        "Label_Top3",
        "Target_Finish_Rank",
        "Odds",
        "Ninki",
        "Market_Implied_Prob",
        "Fold",
    ]

    base_df: Optional[pd.DataFrame] = None
    prob_series_by_model: Dict[str, pd.Series] = {}

    for model_name, path in oof_paths_by_model.items():
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"OOF Parquet not found for '{model_name}': {path}"
            )

        df_m = pd.read_parquet(path)
        if df_m.duplicated(subset=["Race_SK", "Gate_No"]).any():
            raise ValueError(
                f"Duplicate (Race_SK, Gate_No) rows detected in OOF file for '{model_name}'."
            )

        df_m = df_m.sort_values(["Race_SK", "Gate_No"]).reset_index(drop=True)
        if base_df is None:
            keep = [c for c in meta_cols if c in df_m.columns]
            base_df = df_m[keep].copy()
        else:
            base_df = base_df.merge(
                df_m[["Race_SK", "Gate_No"]],
                on=["Race_SK", "Gate_No"],
                how="inner",
            )

        indexed = df_m.set_index(["Race_SK", "Gate_No"])["race_prob"]
        prob_series_by_model[model_name] = indexed

    assert base_df is not None
    base_df = base_df.sort_values(["Race_SK", "Gate_No"]).reset_index(drop=True)
    multi_idx = pd.MultiIndex.from_frame(base_df[["Race_SK", "Gate_No"]])

    aligned_probs: Dict[str, np.ndarray] = {}
    for model_name, s in prob_series_by_model.items():
        aligned_probs[model_name] = s.reindex(multi_idx).to_numpy(
            dtype=np.float64
        )

    return base_df, aligned_probs


def compute_race_metrics(
    df_eval: pd.DataFrame, race_probs: np.ndarray
) -> dict[str, float]:
    """Computes standardized race-level ranking and calibration metrics for sidecar metadata."""
    eval_cols = ["Race_SK", "Label_Win", "Label_Top3"]
    if "Target_Finish_Rank" in df_eval.columns:
        eval_cols.append("Target_Finish_Rank")

    eval_df = df_eval[eval_cols].copy()
    eval_df["prob"] = race_probs

    if "Target_Finish_Rank" in eval_df.columns:
        eval_df["rel"] = np.select(
            [
                eval_df["Target_Finish_Rank"] == 1,
                eval_df["Target_Finish_Rank"] == 2,
                eval_df["Target_Finish_Rank"] == 3,
            ],
            [3.0, 2.0, 1.0],
            default=0.0,
        )
    else:
        eval_df["rel"] = np.where(
            eval_df["Label_Win"] == 1,
            3.0,
            np.where(eval_df["Label_Top3"] == 1, 1.5, 0.0),
        )

    ndcg_list = []
    top1_wins = 0
    top1_top3 = 0
    total_races = 0

    for _, group in eval_df.groupby("Race_SK", sort=False):
        if len(group) < 2:
            continue
        total_races += 1
        y_true_rel = group["rel"].to_numpy().reshape(1, -1)
        y_score = group["prob"].to_numpy().reshape(1, -1)
        if y_true_rel.sum() > 0:
            ndcg_list.append(ndcg_score(y_true_rel, y_score, k=3))

        top_idx = group["prob"].idxmax()
        top1_wins += int(group.loc[top_idx, "Label_Win"] == 1)
        top1_top3 += int(group.loc[top_idx, "Label_Top3"] == 1)

    ll = float(
        log_loss(
            eval_df["Label_Win"].to_numpy(),
            np.clip(eval_df["prob"].to_numpy(), 1e-7, 1.0 - 1e-7),
        )
    )

    return {
        "Mean_NDCG@3": round(float(np.mean(ndcg_list)) if ndcg_list else 0.0, 4),
        "Top1_Win_Rate": round(top1_wins / max(total_races, 1), 4),
        "Top3_Place_Rate": round(top1_top3 / max(total_races, 1), 4),
        "LogLoss": round(ll, 4),
    }


def build_oof_dataframe(
    df_val: pd.DataFrame,
    raw_scores: np.ndarray,
    race_probs: np.ndarray,
    folds: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Builds standardized OOF DataFrame for downstream ensemble blending and dashboard analysis."""
    optional_cols = ["Target_Finish_Rank", "Odds", "Ninki", "Market_Implied_Prob"]
    cols = ["Race_SK", "Race_Year", "Gate_No", "Label_Win", "Label_Top3"] + [
        c for c in optional_cols if c in df_val.columns
    ]
    oof = df_val[cols].copy()
    if folds is not None:
        oof["Fold"] = np.asarray(folds, dtype=np.int32)
    elif "Fold" in df_val.columns:
        oof["Fold"] = df_val["Fold"].to_numpy(dtype=np.int32)
    oof["raw_score"] = np.asarray(raw_scores, dtype=np.float32)
    oof["race_prob"] = np.asarray(race_probs, dtype=np.float32)
    return oof


def save_model_artifacts(
    training_dir: str,
    model_name: str,
    model_type: str,
    feature_cols: list[str],
    importances_gain: dict[str, float],
    importances_split: dict[str, int],
    val_metrics: dict[str, float],
    oof_df: pd.DataFrame,
    fitted_model=None,
    sample_input: Optional[np.ndarray] = None,
    target_opset: int = 15,
    extra_meta: Optional[Dict[str, Any]] = None,
):
    """Exports ONNX + .meta.json via CommonModelExporter and saves OOF Parquet."""
    if fitted_model is None:
        raise ValueError(
            "fitted_model must be provided to export via CommonModelExporter."
        )

    exporter_type_map = {
        "lightgbm": "lightgbm",
        "catboost": "catboost",
        "xgboost": "xgboost",
        "listwise_softmax": "pytorch",
        "tabnet": "pytorch",
        "pytorch": "pytorch",
    }
    resolved_exporter_type = exporter_type_map.get(
        model_type.lower(), model_type.lower()
    )

    if not hasattr(fitted_model, "feature_importances_") and importances_gain:
        try:
            fitted_model.feature_importances_ = np.array(
                [float(importances_gain.get(c, 0.0)) for c in feature_cols],
                dtype=np.float32,
            )
        except Exception:
            pass

    merged_extra: Dict[str, Any] = {
        "architecture": model_type,
        "validation_metrics": val_metrics,
        "feature_importances": {
            "gain": importances_gain or {},
            "split": importances_split or {},
        },
        "oof_rows": int(len(oof_df)),
        "oof_races": (
            int(oof_df["Race_SK"].nunique()) if "Race_SK" in oof_df.columns else 0
        ),
    }
    if extra_meta:
        merged_extra.update(extra_meta)

    onnx_path = CommonModelExporter.export(
        model=fitted_model,
        num_features=len(feature_cols),
        numeric_features=feature_cols,
        categorical_features=[],
        name=model_name,
        model_type=resolved_exporter_type,
        as_single_tensor=True,
        target_opset=target_opset,
        extra_metadata=merged_extra,
    )

    if sample_input is not None:
        CommonModelExporter.verify_export(onnx_path, sample_input)

    os.makedirs(os.path.join(training_dir, "oof"), exist_ok=True)
    oof_path = os.path.join(training_dir, "oof", f"{model_name}_oof.parquet")
    oof_df.to_parquet(oof_path, index=False)
    print(f"Saved OOF     -> {oof_path}")
    print(f"Val Metrics   -> {val_metrics}")


def parse_cli_args(
    model_label: str = "Model",
    extra_args_fn: Optional[Callable[[argparse.ArgumentParser], None]] = None,
) -> argparse.Namespace:
    """Parses shared multi-Parquet CLI flags and optional model-specific arguments."""
    parser = argparse.ArgumentParser(
        description=f"Train {model_label} across one or more feature Parquet files."
    )
    parser.add_argument(
        "--parquet",
        nargs="+",
        required=True,
        help=(
            "One or more Parquet filenames/paths or wildcard patterns "
            "(e.g., *.parquet)"
        ),
    )
    parser.add_argument(
        "--feature-set",
        default="auto",
        choices=[
            "auto",
            "no_market",
            "no_market_pedigree",
            "standard",
            "market_pedigree",
        ],
    )
    parser.add_argument("--train-start", type=int, default=2016)
    parser.add_argument("--val-year", type=int, default=2025)
    parser.add_argument(
        "--suffix",
        default=None,
        help="Optional suffix appended to each generated model name",
    )

    if extra_args_fn is not None:
        extra_args_fn(parser)

    return parser.parse_args()


def run_cli_training(
    model_label: str,
    train_fn: Callable[[str, str, argparse.Namespace], None],
    extra_args_fn: Optional[Callable[[argparse.ArgumentParser], None]] = None,
):
    """Resolves Parquet globs from PARQUET_DIR and writes artifacts via CommonModelExporter."""
    args = parse_cli_args(model_label=model_label, extra_args_fn=extra_args_fn)
    parquet_paths = resolve_parquet_paths(args.parquet, get_parquet_dir())
    output_dir = get_training_dir()

    for idx, pq_path in enumerate(parquet_paths, start=1):
        print(
            f"\n[{idx}/{len(parquet_paths)}] Training {model_label} on "
            f"{os.path.basename(pq_path)}..."
        )
        train_fn(pq_path, output_dir, args)
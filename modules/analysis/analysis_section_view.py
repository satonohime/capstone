from datetime import datetime, timezone
import glob
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
import numpy as np
import onnxruntime as ort
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.optimize import minimize
from sklearn.metrics import brier_score_loss, log_loss
import streamlit as st

# Ensure training_utils.py is importable whether launched from root or subpackage
_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, ".."))
for _p in (_CURRENT_DIR, _PROJECT_ROOT, os.getenv("ML_TRAINING_DIR")):
    if _p and os.path.exists(os.path.join(_p, "training_utils.py")):
        if _p not in sys.path:
            sys.path.insert(0, _p)
        break

try:
    from ml_training.training_utils import (
        align_oof_predictions,
        build_oof_dataframe,
        compute_race_metrics,
        detect_feature_set_from_parquet,
        fit_temperature_scaler,
        get_experiment_log_path,
        get_feature_columns,
        get_parquet_dir,
        get_sidecar_dir,
        get_training_dir,
        list_available_parquets,
        race_normalize_scores,
        sanitize_feature_dataframe,
        upsert_experiment_log,
    )
except ModuleNotFoundError:
    from training_utils import (
        align_oof_predictions,
        build_oof_dataframe,
        compute_race_metrics,
        detect_feature_set_from_parquet,
        fit_temperature_scaler,
        get_experiment_log_path,
        get_feature_columns,
        get_parquet_dir,
        get_sidecar_dir,
        get_training_dir,
        list_available_parquets,
        race_normalize_scores,
        sanitize_feature_dataframe,
        upsert_experiment_log,
    )

load_dotenv()


# ---------------------------------------------------------------------------
# Discovery & Metadata Helpers
# ---------------------------------------------------------------------------
def _get_ort_providers() -> List[str]:
    available = ort.get_available_providers()
    if "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def _create_ort_session(onnx_path: str) -> ort.InferenceSession:
    providers = _get_ort_providers()
    try:
        return ort.InferenceSession(onnx_path, providers=providers)
    except Exception:
        return ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])


def _get_export_and_sidecar_dirs() -> Tuple[str, str, str]:
    training_dir = get_training_dir()
    export_dir = os.getenv("MODEL_EXPORT_PATH", os.path.join(training_dir, "models"))
    try:
        sidecar_dir = get_sidecar_dir()
    except EnvironmentError:
        sidecar_dir = os.path.join(training_dir, "sidecars")
    return training_dir, export_dir, sidecar_dir


def _get_model_arch(model_name: str, model_meta: dict) -> str:
    extra = model_meta.get("extra_metadata") or {}
    arch = (
        extra.get("architecture")
        or model_meta.get("architecture")
        or model_meta.get("model_type")
        or model_name
    )
    return str(arch).strip() or "other"


def _get_num_features(model_meta: dict) -> int:
    if "num_features" in model_meta and model_meta["num_features"] is not None:
        return int(model_meta["num_features"])
    feats = model_meta.get("features") or model_meta.get("numeric_features") or []
    return len(feats)


def _extract_market_log_probs(df: pd.DataFrame) -> Tuple[bool, np.ndarray]:
    """Derives log market implied win probabilities per race from Odds (or fallback column)."""
    zeros = np.zeros(len(df), dtype=np.float64)
    if "Odds" in df.columns and df["Odds"].notna().any():
        valid_odds = pd.to_numeric(df["Odds"], errors="coerce")
        valid_odds = valid_odds.where(valid_odds >= 1.0)
        raw_imp = 1.0 / valid_odds
        mkt_p = (
            raw_imp / raw_imp.groupby(df["Race_SK"]).transform("sum")
        ).to_numpy(dtype=np.float64)
        valid_mask = np.isfinite(mkt_p) & (mkt_p > 0.0)
        if valid_mask.any():
            safe_mkt = np.where(valid_mask, np.clip(mkt_p, 1e-7, 1.0), 1.0)
            return True, np.where(valid_mask, np.log(safe_mkt), 0.0)

    if "Market_Implied_Prob" in df.columns and df["Market_Implied_Prob"].notna().any():
        mkt_vals = pd.to_numeric(df["Market_Implied_Prob"], errors="coerce").fillna(
            1.0 / 16.0
        )
        return True, np.log(np.clip(mkt_vals.to_numpy(dtype=np.float64), 1e-7, 1.0))

    return False, zeros


def discover_exported_models() -> Dict[str, dict]:
    """Discovers all exported models and merges their sidecar JSON metadata."""
    training_dir, export_dir, sidecar_dir = _get_export_and_sidecar_dirs()

    sidecar_candidates = []
    for d in (sidecar_dir, os.path.join(training_dir, "sidecars"), training_dir):
        if d and os.path.exists(d):
            sidecar_candidates.extend(glob.glob(os.path.join(d, "*.meta.json")))
            sidecar_candidates.extend(glob.glob(os.path.join(d, "*.json")))

    registry: Dict[str, dict] = {}
    for sc_path in sorted(sidecar_candidates):
        fname = os.path.basename(sc_path)
        model_name = (
            fname[: -len(".meta.json")]
            if fname.endswith(".meta.json")
            else os.path.splitext(fname)[0]
        )
        if model_name in registry:
            continue

        try:
            with open(sc_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            continue

        onnx_path = None
        for od in (export_dir, os.path.join(training_dir, "models"), training_dir):
            candidate = os.path.join(od, f"{model_name}.onnx")
            if os.path.exists(candidate):
                onnx_path = candidate
                break

        oof_path = os.path.join(training_dir, "oof", f"{model_name}_oof.parquet")
        meta["_sidecar_path"] = sc_path
        meta["_onnx_path"] = onnx_path
        meta["_oof_path"] = oof_path if os.path.exists(oof_path) else None
        registry[model_name] = meta

    return registry


def _extract_positive_class_scores(out_src: Any) -> Optional[np.ndarray]:
    """Extracts class-1 probabilities when out_src is a sequence/array of {label: prob} dicts."""
    if isinstance(out_src, (list, tuple)):
        items = out_src
    elif isinstance(out_src, np.ndarray) and out_src.dtype == object:
        items = out_src.ravel().tolist()
    else:
        return None

    if not items or not isinstance(items[0], dict):
        return None

    scores = np.empty(len(items), dtype=np.float32)
    for i, d in enumerate(items):
        if not isinstance(d, dict):
            scores[i] = 0.0
            continue
        for key in (1, "1", True, "true"):
            if key in d:
                scores[i] = float(d[key])
                break
        else:
            vals = list(d.values())
            scores[i] = float(vals[-1]) if vals else 0.0
    return scores


def extract_universal_race_probs(
    df_eval: pd.DataFrame,
    onnx_outputs: list,
    model_meta: dict,
    model_name: str = "",
) -> Tuple[np.ndarray, np.ndarray]:
    """Extracts 1D raw scores and race-normalized probabilities from any ONNX model."""
    out_src = (
        onnx_outputs[1]
        if len(onnx_outputs) >= 2 and onnx_outputs[1] is not None
        else onnx_outputs[0]
    )

    dict_scores = _extract_positive_class_scores(out_src)
    if dict_scores is not None:
        raw_scores = dict_scores
    else:
        arr = np.asarray(out_src)
        if arr.dtype == object:
            raw_scores = np.array(
                [
                    float(np.asarray(x).ravel()[-1]) if np.size(x) > 0 else 0.0
                    for x in arr.ravel()
                ],
                dtype=np.float32,
            )
        else:
            raw_scores = (
                arr[:, 1] if arr.ndim == 2 and arr.shape[1] >= 2 else arr.ravel()
            ).astype(np.float32)

    raw_scores = np.nan_to_num(raw_scores, nan=0.0, posinf=0.0, neginf=0.0)

    arch = _get_model_arch(model_name, model_meta).lower()
    is_logit = (
        "softmax" in arch
        or float(np.min(raw_scores)) < -1e-4
        or float(np.max(raw_scores)) > 1.0001
    )

    race_probs = race_normalize_scores(df_eval, raw_scores, is_logit=is_logit)
    return raw_scores, race_probs


@st.cache_data(ttl=300, show_spinner="Loading OOF validation predictions...")
def load_oof_evaluation_df(model_name: str, model_meta: dict) -> pd.DataFrame:
    """Loads pre-computed OOF predictions and filters fragmented Race_SK groups."""
    oof_path = model_meta.get("_oof_path")
    if not oof_path or not os.path.exists(oof_path):
        raise FileNotFoundError(f"Saved OOF file not found for '{model_name}'.")

    oof_df = pd.read_parquet(oof_path)

    if "Race_SK" in oof_df.columns and "Label_Win" in oof_df.columns:
        race_counts = oof_df.groupby("Race_SK")["Label_Win"].transform("count")
        race_winners = oof_df.groupby("Race_SK")["Label_Win"].transform("sum")
        oof_df = oof_df[(race_counts >= 5) & (race_winners >= 1)].copy()

    if "Odds" in oof_df.columns:
        oof_df.loc[oof_df["Odds"] < 1.0, "Odds"] = np.nan

    arch = _get_model_arch(model_name, model_meta).lower()
    if arch == "ensemble" and "race_prob" in oof_df.columns:
        oof_df["race_prob"] = race_normalize_scores(
            oof_df, oof_df["race_prob"].to_numpy(), is_logit=False
        )
        return oof_df

    is_logit = (
        "softmax" in arch
        or float(oof_df["raw_score"].min()) < -1e-4
        or float(oof_df["raw_score"].max()) > 1.0001
    )
    oof_df["race_prob"] = race_normalize_scores(
        oof_df, oof_df["raw_score"].to_numpy(), is_logit=is_logit
    )
    return oof_df


def run_live_onnx_inference(
    model_name: str,
    model_meta: dict,
    parquet_path: str,
    eval_year: int,
) -> pd.DataFrame:
    """Executes live ONNX Runtime inference (single model or Benter-calibrated ensemble)."""
    if model_meta.get("model_type") == "ensemble" or "base_models" in model_meta:
        base_models: List[str] = model_meta.get("base_models", [])
        temperatures: Dict[str, float] = model_meta.get("temperatures", {})
        weights: Dict[str, float] = model_meta.get("weights", {})
        market_beta: float = float(model_meta.get("market_beta", 0.0))

        if not base_models:
            raise ValueError(f"Ensemble '{model_name}' has no 'base_models' defined.")

        all_models = discover_exported_models()
        base_eval_df: Optional[pd.DataFrame] = None
        combined_logits: Optional[np.ndarray] = None

        for b_name in base_models:
            w = float(weights.get(b_name, 0.0))
            if w <= 0.0:
                continue
            if b_name not in all_models:
                raise FileNotFoundError(
                    f"Base model '{b_name}' required by ensemble '{model_name}' was not found."
                )

            b_df = run_live_onnx_inference(
                model_name=b_name,
                model_meta=all_models[b_name],
                parquet_path=parquet_path,
                eval_year=eval_year,
            )
            if b_df.empty:
                return pd.DataFrame()

            if base_eval_df is None:
                base_eval_df = b_df.drop(columns=["raw_score", "race_prob"]).copy()
                combined_logits = np.zeros(len(base_eval_df), dtype=np.float64)

            temp = max(float(temperatures.get(b_name, 1.0)), 1e-3)
            p = np.clip(b_df["race_prob"].to_numpy(dtype=np.float64), 1e-7, 1.0)
            cal_p = race_normalize_scores(
                base_eval_df, np.log(p) / temp, is_logit=True
            )
            combined_logits += w * np.log(np.clip(cal_p, 1e-7, 1.0))

        assert base_eval_df is not None and combined_logits is not None

        if market_beta > 0.0:
            has_mkt, mkt_log = _extract_market_log_probs(base_eval_df)
            if has_mkt:
                combined_logits = combined_logits + market_beta * mkt_log

        ens_probs = race_normalize_scores(
            base_eval_df, combined_logits, is_logit=True
        )
        base_eval_df["raw_score"] = combined_logits.astype(np.float32)
        base_eval_df["race_prob"] = ens_probs
        return base_eval_df

    onnx_path = model_meta.get("_onnx_path")
    if not onnx_path or not os.path.exists(onnx_path):
        raise FileNotFoundError(f"ONNX file not found for model '{model_name}'.")
    if not parquet_path or not os.path.exists(parquet_path):
        raise FileNotFoundError(f"Evaluation Parquet not found: '{parquet_path}'.")

    feature_cols = model_meta.get("features") or model_meta.get("numeric_features")
    if not feature_cols:
        fset = detect_feature_set_from_parquet(parquet_path)
        feature_cols = get_feature_columns(fset)

    df = pd.read_parquet(parquet_path)
    if eval_year is not None and "Race_Year" in df.columns:
        race_yr = pd.to_numeric(df["Race_Year"], errors="coerce")
        df = df[race_yr == int(eval_year)].copy()

    df = sanitize_feature_dataframe(df, feature_cols)
    df = df.sort_values(["Race_SK", "Gate_No"]).reset_index(drop=True)
    if df.empty:
        return pd.DataFrame()

    for col in feature_cols:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")

    X_eval = df[feature_cols].to_numpy(dtype=np.float32)

    arch = _get_model_arch(model_name, model_meta).lower()
    if any(k in arch for k in ("softmax", "tabnet", "pytorch")):
        col_means = np.nan_to_num(np.nanmean(X_eval, axis=0), nan=0.0)
        nan_mask = np.isnan(X_eval)
        if nan_mask.any():
            X_eval = np.where(nan_mask, col_means, X_eval).astype(np.float32)

    sess = _create_ort_session(onnx_path)
    inputs_meta = sess.get_inputs()
    if len(inputs_meta) == 1:
        feed = {inputs_meta[0].name: X_eval}
    else:
        feed = {inp.name: X_eval[:, [idx]] for idx, inp in enumerate(inputs_meta)}

    onnx_outputs = sess.run(None, feed)
    raw_scores, race_probs = extract_universal_race_probs(
        df, onnx_outputs, model_meta, model_name=model_name
    )
    
    keep_cols = [
        c
        for c in [
            "Race_SK",
            "Race_Year",
            "Gate_No",
            "Label_Win",
            "Label_Top3",
            "Target_Finish_Rank",
            "Odds",
            "Ninki",
        ]
        if c in df.columns
    ]
    eval_df = df[keep_cols].copy()
    eval_df["raw_score"] = raw_scores
    eval_df["race_prob"] = race_probs
    return eval_df


# ---------------------------------------------------------------------------
# Universal Calibration, Ranking & ROI Analytics
# ---------------------------------------------------------------------------
def compute_calibration_table(
    eval_df: pd.DataFrame, prob_col: str = "race_prob", n_bins: int = 10
) -> Tuple[pd.DataFrame, float, float]:
    """Computes universal fixed-width probability calibration bins, ECE, and Brier Score."""
    probs = np.clip(eval_df[prob_col].to_numpy(dtype=np.float64), 0.0, 1.0)
    y_true = eval_df["Label_Win"].to_numpy(dtype=np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bins[0] = -0.001
    bin_labels = [f"({bins[i]:.3g}, {bins[i+1]:.1f}]" for i in range(n_bins)]

    bucket_series = pd.cut(probs, bins=bins, labels=bin_labels, include_lowest=True)
    grouped = (
        pd.DataFrame({"Bin": bucket_series, "prob": probs, "win": y_true})
        .groupby("Bin", observed=False)
        .agg(
            Runners=("win", "count"),
            Predicted_Mean=("prob", "mean"),
            Actual_Mean=("win", "mean"),
        )
        .reset_index()
    )

    total_runners = max(len(eval_df), 1)
    grouped["Predicted (%)"] = (grouped["Predicted_Mean"].fillna(0.0) * 100).round(2)
    grouped["Actual (%)"] = (grouped["Actual_Mean"].fillna(0.0) * 100).round(2)
    grouped["Abs_Gap (%)"] = (
        (grouped["Predicted (%)"] - grouped["Actual (%)"]).abs().round(2)
    )

    valid = grouped[grouped["Runners"] > 0]
    ece = float(
        np.sum(
            (valid["Runners"] / total_runners)
            * np.abs(valid["Predicted_Mean"] - valid["Actual_Mean"])
        )
    )
    brier = float(brier_score_loss(y_true, probs))
    return grouped, round(ece, 5), round(brier, 5)


def compute_universal_summary_metrics(
    eval_df: pd.DataFrame, compute_live_ndcg: bool = False
) -> dict:
    """Computes race-level ranking, exotic box, market agreement, and probability metrics."""
    probs = np.clip(
        eval_df["race_prob"].to_numpy(dtype=np.float64), 1e-7, 1.0 - 1e-7
    )
    y_win = eval_df["Label_Win"].to_numpy(dtype=np.int32)

    ll = float(log_loss(y_win, probs))
    brier = float(brier_score_loss(y_win, probs))
    _, ece, _ = compute_calibration_table(eval_df, prob_col="race_prob", n_bins=10)

    ranked = eval_df.sort_values(
        ["Race_SK", "race_prob"], ascending=[True, False]
    ).copy()
    ranked["pred_rank"] = ranked.groupby("Race_SK").cumcount() + 1

    top1 = ranked[ranked["pred_rank"] == 1].copy()
    top2 = ranked[ranked["pred_rank"] == 2][["Race_SK", "race_prob"]].rename(
        columns={"race_prob": "prob_2nd"}
    )
    top1 = top1.merge(top2, on="Race_SK", how="left")

    n_races = max(len(top1), 1)
    top1_win_rate = float(top1["Label_Win"].mean())
    top1_place_rate = (
        float(top1["Label_Top3"].mean()) if "Label_Top3" in top1.columns else 0.0
    )
    avg_margin_pct = round(
        float((top1["race_prob"] - top1["prob_2nd"].fillna(0.0)).mean() * 100.0), 2
    )

    winners_only = ranked[ranked["Label_Win"] == 1]
    mrr_val = (
        round(float((1.0 / winners_only["pred_rank"]).mean()), 4)
        if not winners_only.empty
        else None
    )

    quinella_box_pct = None
    trifecta_box_pct = None
    if "Target_Finish_Rank" in ranked.columns:
        valid_finish = ranked[ranked["Target_Finish_Rank"].notna()].copy()
        if not valid_finish.empty:
            q_hits = (
                valid_finish[valid_finish["pred_rank"] <= 2]
                .groupby("Race_SK")["Target_Finish_Rank"]
                .apply(lambda s: {1, 2}.issubset(set(s.astype(int))))
            )
            if len(q_hits) > 0:
                quinella_box_pct = round(float(q_hits.mean() * 100.0), 2)

            t_hits = (
                valid_finish[valid_finish["pred_rank"] <= 3]
                .groupby("Race_SK")["Target_Finish_Rank"]
                .apply(lambda s: {1, 2, 3}.issubset(set(s.astype(int))))
            )
            if len(t_hits) > 0:
                trifecta_box_pct = round(float(t_hits.mean() * 100.0), 2)

    flat_roi = None
    fav_agree_pct = None
    contrarian_win_pct = None
    contrarian_roi_pct = None

    if "Odds" in top1.columns and top1["Odds"].notna().any():
        valid_picks = top1.dropna(subset=["Odds"])
        if len(valid_picks) > 0:
            payouts = np.where(
                valid_picks["Label_Win"] == 1, valid_picks["Odds"], 0.0
            )
            flat_roi = round(float(np.mean(payouts) * 100.0), 2)

    if "Ninki" in top1.columns and top1["Ninki"].notna().any():
        valid_ninki = top1[top1["Ninki"] > 0]
        if len(valid_ninki) > 0:
            fav_agree_pct = round(
                float((valid_ninki["Ninki"] == 1).mean() * 100.0), 2
            )
            contrarian = valid_ninki[valid_ninki["Ninki"] > 1]
            if len(contrarian) > 0:
                contrarian_win_pct = round(
                    float((contrarian["Label_Win"] == 1).mean() * 100.0), 2
                )
                if "Odds" in contrarian.columns and contrarian["Odds"].notna().any():
                    c_valid_odds = contrarian.dropna(subset=["Odds"])
                    if len(c_valid_odds) > 0:
                        c_payouts = np.where(
                            c_valid_odds["Label_Win"] == 1, c_valid_odds["Odds"], 0.0
                        )
                        contrarian_roi_pct = round(
                            float(np.mean(c_payouts) * 100.0), 2
                        )

    live_ndcg = None
    if compute_live_ndcg and "Target_Finish_Rank" in eval_df.columns:
        race_m = compute_race_metrics(eval_df, eval_df["race_prob"].to_numpy())
        live_ndcg = race_m.get("Mean_NDCG@3")

    return {
        "Evaluated_Races": n_races,
        "Evaluated_Runners": len(eval_df),
        "Mean_NDCG@3": live_ndcg,
        "MRR": mrr_val,
        "Top1_Win_Pct": round(top1_win_rate * 100, 2),
        "Top1_Top3_Pct": round(top1_place_rate * 100, 2),
        "Top1_Flat_ROI_Pct": flat_roi,
        "Quinella_Box_Pct": quinella_box_pct,
        "Trifecta_Box_Pct": trifecta_box_pct,
        "Fav_Agree_Pct": fav_agree_pct,
        "Contrarian_Win_Pct": contrarian_win_pct,
        "Contrarian_ROI_Pct": contrarian_roi_pct,
        "Avg_Top1_Margin_Pct": avg_margin_pct,
        "Race_LogLoss": round(ll, 4),
        "Brier_Score": round(brier, 5),
        "Calibration_ECE": ece,
    }


def compute_ev_roi_table(eval_df: pd.DataFrame) -> pd.DataFrame:
    """Evaluates betting performance across Expected Value (race_prob * Odds) thresholds."""
    if "Odds" not in eval_df.columns:
        return pd.DataFrame()

    df = eval_df.dropna(subset=["Odds", "race_prob"]).copy()
    df = df[df["Odds"] > 1.0].copy()
    df["EV"] = df["race_prob"] * df["Odds"]

    thresholds = [0.8, 0.9, 1.0, 1.05, 1.10, 1.20, 1.35]
    rows = []
    for thresh in thresholds:
        sub = df[(df["EV"] >= thresh) & (df["race_prob"] >= 0.05)]
        n_bets = len(sub)
        if n_bets == 0:
            continue
        wins = int(sub["Label_Win"].sum())
        returned = float((sub["Label_Win"] * sub["Odds"]).sum())
        rows.append({
            "Min EV Threshold": f"EV >= {thresh:.2f} (Prob >= 5%)",
            "Bets Placed": n_bets,
            "Winners": wins,
            "Hit Rate (%)": round((wins / n_bets) * 100.0, 2),
            "Avg Odds": round(float(sub["Odds"].mean()), 2),
            "Flat ROI (%)": round((returned / n_bets) * 100.0, 2),
            "Net Units": round(returned - n_bets, 2),
        })
    return pd.DataFrame(rows)


def extract_normalized_importances(model_meta: dict) -> pd.DataFrame:
    """Extracts and normalizes feature importances across architectures."""
    fi_block = (
        model_meta.get("feature_importances")
        or model_meta.get("extra_metadata", {}).get("feature_importances")
        or {}
    )
    raw_dict = (
        fi_block.get("gain")
        or fi_block.get("default")
        or fi_block.get("abs_coef")
        or {}
    )
    if not raw_dict:
        return pd.DataFrame()

    split_dict = fi_block.get("split", {})
    df_fi = pd.DataFrame([
        {
            "Feature": k,
            "Raw Importance": float(v),
            "Splits": int(split_dict.get(k, 0)),
        }
        for k, v in raw_dict.items()
    ])
    total = df_fi["Raw Importance"].abs().sum()
    df_fi["Share (%)"] = (
        (df_fi["Raw Importance"].abs() / total * 100.0).round(2)
        if total > 0
        else 0.0
    )
    return df_fi.sort_values("Share (%)", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# In-Dashboard Benter Ensemble Trainer
# ---------------------------------------------------------------------------
def _fit_and_save_ensemble_ui(
    ensemble_name: str,
    selected_models: List[str],
    models_registry: Dict[str, dict],
    use_market_anchor: bool = False,
    beta_max: float = 1.5,
    beta_reg_strength: float = 0.0,
    beta_prior: float = 0.4,
    fit_temperatures: bool = True,
    temp_bounds: Tuple[float, float] = (0.5, 2.0),
    weight_reg_strength: float = 0.0,
) -> dict:
    """Fits per-model temperatures and Benter log-linear weights from OOF files."""
    training_dir, _, sidecar_dir = _get_export_and_sidecar_dirs()
    oof_dir = os.path.join(training_dir, "oof")

    oof_map: Dict[str, str] = {}
    for m_name in selected_models:
        oof_path = models_registry[m_name].get("_oof_path")
        if not oof_path or not os.path.exists(oof_path):
            raise FileNotFoundError(
                f"Base model '{m_name}' is missing its OOF Parquet file."
            )
        oof_map[m_name] = oof_path

    base_df, aligned_probs = align_oof_predictions(oof_map)
    if base_df.empty:
        raise ValueError("Inner join across selected OOF files produced 0 matching rows.")

    model_names = list(aligned_probs.keys())
    y_win = base_df["Label_Win"].to_numpy(dtype=np.int32)

    t_low, t_high = float(temp_bounds[0]), float(temp_bounds[1])
    if t_low <= 0.0 or t_high < t_low:
        raise ValueError("Invalid temperature bounds.")

    temperatures: Dict[str, float] = {}
    calibrated_log_matrix = np.zeros(
        (len(base_df), len(model_names)), dtype=np.float64
    )
    cal_logs = []

    for idx, m_name in enumerate(model_names):
        raw_p = aligned_probs[m_name]
        raw_ll = float(log_loss(y_win, np.clip(raw_p, 1e-7, 1.0 - 1e-7)))

        if fit_temperatures:
            fitted_t = float(fit_temperature_scaler(base_df, raw_p))
            temp = round(float(np.clip(fitted_t, t_low, t_high)), 5)
        else:
            temp = 1.0

        temperatures[m_name] = temp
        cal_p = race_normalize_scores(
            base_df, np.log(np.clip(raw_p, 1e-7, 1.0)) / temp, is_logit=True
        )
        cal_ll = float(log_loss(y_win, np.clip(cal_p, 1e-7, 1.0 - 1e-7)))
        calibrated_log_matrix[:, idx] = np.log(np.clip(cal_p, 1e-7, 1.0))
        cal_logs.append({
            "Base Model": m_name,
            "Temperature (T)": temp,
            "Raw OOF LogLoss": round(raw_ll, 4),
            "Calibrated LogLoss": round(cal_ll, 4),
        })

    has_mkt, mkt_log = (
        _extract_market_log_probs(base_df)
        if use_market_anchor
        else (False, np.zeros(len(base_df), dtype=np.float64))
    )

    n_models = len(model_names)
    uniform_w = np.full(n_models, 1.0 / n_models, dtype=np.float64)
    beta_cap = max(0.0, float(beta_max))
    use_beta_opt = has_mkt and beta_cap > 0.0
    init_beta = float(np.clip(beta_prior if use_beta_opt else 0.0, 0.0, beta_cap))

    x0 = np.concatenate([uniform_w, [init_beta]]) if use_beta_opt else uniform_w
    bounds = (
        [(0.0, 1.0)] * n_models + [(0.0, beta_cap)]
        if use_beta_opt
        else [(0.0, 1.0)] * n_models
    )
    constraints = [{"type": "eq", "fun": lambda x: np.sum(x[:n_models]) - 1.0}]

    def _obj(params: np.ndarray) -> float:
        w_vec = params[:n_models]
        logits = calibrated_log_matrix @ w_vec
        if use_beta_opt:
            logits = logits + params[n_models] * mkt_log
        probs = race_normalize_scores(base_df, logits, is_logit=True)
        ll = float(
            log_loss(y_win, np.clip(probs.astype(np.float64), 1e-7, 1.0 - 1e-7))
        )
        pen = float(weight_reg_strength) * float(np.sum((w_vec - uniform_w) ** 2))
        if use_beta_opt:
            pen += float(beta_reg_strength) * float(
                (params[n_models] - beta_prior) ** 2
            )
        return ll + pen

    res = minimize(
        _obj,
        x0=x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 500, "ftol": 1e-9},
    )

    opt_w = np.clip(res.x[:n_models], 0.0, 1.0)
    opt_w = opt_w / max(float(opt_w.sum()), 1e-12)
    weights = {
        m_name: round(float(opt_w[i]), 5) for i, m_name in enumerate(model_names)
    }
    market_beta = (
        round(float(np.clip(res.x[n_models], 0.0, beta_cap)), 5)
        if use_beta_opt
        else 0.0
    )

    for row in cal_logs:
        row["Learned Weight"] = weights[row["Base Model"]]

    combined_logits = calibrated_log_matrix @ opt_w
    if use_beta_opt and market_beta > 0.0:
        combined_logits += market_beta * mkt_log

    ens_probs = race_normalize_scores(base_df, combined_logits, is_logit=True)
    val_metrics = compute_race_metrics(base_df, ens_probs)

    union_features: List[str] = []
    for m_name in model_names:
        m_sc = models_registry[m_name]
        for feat in m_sc.get("features") or m_sc.get("numeric_features") or []:
            if feat not in union_features:
                union_features.append(feat)

    os.makedirs(sidecar_dir, exist_ok=True)
    sidecar_path = os.path.join(sidecar_dir, f"{ensemble_name}.meta.json")
    sidecar_payload = {
        "model_name": ensemble_name,
        "model_type": "ensemble",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "num_features": len(union_features),
        "features": union_features,
        "base_models": model_names,
        "temperatures": temperatures,
        "weights": weights,
        "market_beta": market_beta,
        "tuning_config": {
            "use_market_anchor": bool(use_market_anchor),
            "beta_max": beta_cap,
            "beta_reg_strength": float(beta_reg_strength),
            "beta_prior": float(beta_prior),
            "fit_temperatures": bool(fit_temperatures),
            "temp_bounds": [t_low, t_high],
            "weight_reg_strength": float(weight_reg_strength),
        },
        "extra_metadata": {
            "architecture": "ensemble",
            "validation_metrics": val_metrics,
            "oof_rows": int(len(base_df)),
            "oof_races": int(base_df["Race_SK"].nunique()),
        },
    }
    with open(sidecar_path, "w", encoding="utf-8") as f:
        json.dump(sidecar_payload, f, indent=2)

    os.makedirs(oof_dir, exist_ok=True)
    ens_oof_df = build_oof_dataframe(
        base_df, combined_logits.astype(np.float32), ens_probs
    )
    ens_oof_path = os.path.join(oof_dir, f"{ensemble_name}_oof.parquet")
    ens_oof_df.to_parquet(ens_oof_path, index=False)

    # Clear cached live evaluations for this ensemble so re-runs pick up new weights/beta
    for cache_key_name in ("live_eval_cache", "live_summary_cache"):
        cache_dict = st.session_state.get(cache_key_name)
        if isinstance(cache_dict, dict):
            stale_keys = [
                k for k in cache_dict if k.startswith(f"{ensemble_name}::")
            ]
            for k in stale_keys:
                cache_dict.pop(k, None)

    return {
        "sidecar_path": sidecar_path,
        "oof_path": ens_oof_path,
        "metrics": val_metrics,
        "market_beta": market_beta,
        "summary_df": pd.DataFrame(cal_logs),
        "aligned_races": int(base_df["Race_SK"].nunique()),
        "optimizer_nit": int(getattr(res, "nit", 0)),
        "optimizer_msg": str(getattr(res, "message", "")),
    }


# ---------------------------------------------------------------------------
# Directory-Style Model Selector & Ensemble Builder
# ---------------------------------------------------------------------------
def render_model_directory_selector(
    model_names: List[str],
    models_registry: Dict[str, dict],
    key_prefix: str = "tree",
    include_actions: bool = True,
) -> List[str]:
    """Renders a collapsible folder-and-file tree grouped by model architecture."""
    init_key = f"{key_prefix}_initialized"
    chk_prefix = f"{key_prefix}_chk_"

    if init_key not in st.session_state:
        for idx, m_name in enumerate(model_names):
            st.session_state[f"{chk_prefix}{m_name}"] = idx < 5
        st.session_state[init_key] = True
    else:
        for m_name in model_names:
            st.session_state.setdefault(f"{chk_prefix}{m_name}", False)

    folders: Dict[str, List[str]] = {}
    for m_name in model_names:
        arch = _get_model_arch(m_name, models_registry[m_name])
        folders.setdefault(arch, []).append(m_name)

    selected_now = sum(
        1 for m in model_names if st.session_state.get(f"{chk_prefix}{m}", False)
    )

    if include_actions:
        hdr_col, top5_col, all_col, clr_col = st.columns([2.8, 0.75, 0.75, 0.75])
        with hdr_col:
            st.markdown(
                f"**Model Registry** (`{selected_now}/{len(model_names)}` selected)"
            )
        with top5_col:
            if st.button(
                "Top 5", use_container_width=True, key=f"{key_prefix}_btn_top5"
            ):
                for idx, m in enumerate(model_names):
                    st.session_state[f"{chk_prefix}{m}"] = idx < 5
                st.rerun()
        with all_col:
            if st.button(
                "Select All", use_container_width=True, key=f"{key_prefix}_btn_all"
            ):
                for m in model_names:
                    st.session_state[f"{chk_prefix}{m}"] = True
                st.rerun()
        with clr_col:
            if st.button(
                "Clear", use_container_width=True, key=f"{key_prefix}_btn_clear"
            ):
                for m in model_names:
                    st.session_state[f"{chk_prefix}{m}"] = False
                st.rerun()
    else:
        st.markdown(
            f"**Select Base Models** (`{selected_now}/{len(model_names)}` selected)"
        )

    with st.container(border=True):
        for arch in sorted(folders.keys()):
            arch_models = sorted(folders[arch])
            checked_in_folder = sum(
                1
                for m in arch_models
                if st.session_state.get(f"{chk_prefix}{m}", False)
            )
            folder_label = (
                f"📁 {arch}/  ({checked_in_folder}/{len(arch_models)} selected)"
            )
            with st.expander(folder_label, expanded=(checked_in_folder > 0)):
                for m_name in arch_models:
                    m_meta = models_registry[m_name]
                    n_feats = _get_num_features(m_meta)
                    if m_meta.get("model_type") == "ensemble":
                        n_base = len(m_meta.get("base_models", []))
                        file_label = (
                            f"🧩 {m_name}  —  `{n_base} base models · {n_feats} union feats`"
                        )
                    else:
                        oof_tag = "OOF" if m_meta.get("_oof_path") else "ONNX only"
                        file_label = f"📄 {m_name}  —  `{n_feats} feats · {oof_tag}`"
                    st.checkbox(file_label, key=f"{chk_prefix}{m_name}")

    return [
        m_name
        for m_name in model_names
        if st.session_state.get(f"{chk_prefix}{m_name}", False)
    ]


def render_ensemble_builder(models_registry: Dict[str, dict]):
    """Renders an interactive Benter-style ensemble builder with tunable fitting parameters."""
    oof_eligible = sorted([
        m_name
        for m_name, meta in models_registry.items()
        if meta.get("_oof_path") and meta.get("model_type") != "ensemble"
    ])

    with st.expander(
        "🛠️ Build & Calibrate Benter Ensemble (from OOF Splits)", expanded=False
    ):
        if len(oof_eligible) < 2:
            st.info(
                "At least 2 base models with saved `*_oof.parquet` files are required"
                " to train an ensemble."
            )
            return

        c_name, c_mkt = st.columns([2.2, 1.8])
        with c_name:
            ens_name_raw = st.text_input(
                "Ensemble Output Name",
                value="ensemble_benter_v1",
                help="Saved as <name>.meta.json and <name>_oof.parquet",
                key="ens_builder_name",
            )
        with c_mkt:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            use_mkt_anchor = st.checkbox(
                "Include Market Anchor (β · log p_mkt)",
                value=False,
                help="Recommended when blending market-blind (no_market) base models.",
                key="ens_builder_mkt_anchor",
            )

        with st.expander("🎛️ Fitting & Regularization Tuning", expanded=True):
            t1, t2, t3 = st.columns(3)
            with t1:
                beta_max = st.slider(
                    "Max Market β Cap",
                    min_value=0.1,
                    max_value=2.0,
                    value=1.5,
                    step=0.05,
                    disabled=not use_mkt_anchor,
                    key="ens_tune_beta_max",
                )
                beta_prior = st.slider(
                    "Initial / Prior β",
                    min_value=0.0,
                    max_value=1.5,
                    value=0.4,
                    step=0.05,
                    disabled=not use_mkt_anchor,
                    key="ens_tune_beta_prior",
                )
            with t2:
                beta_reg_strength = st.number_input(
                    "β Prior L2 Penalty",
                    min_value=0.0,
                    max_value=20.0,
                    value=0.0,
                    step=0.05,
                    format="%.3f",
                    disabled=not use_mkt_anchor,
                    key="ens_tune_beta_reg",
                )
                weight_reg_strength = st.number_input(
                    "Weight Uniform L2 Penalty",
                    min_value=0.0,
                    max_value=20.0,
                    value=0.0,
                    step=0.05,
                    format="%.3f",
                    help="Pulls simplex weights gently toward 1/N to reduce OOF overfitting.",
                    key="ens_tune_weight_reg",
                )
            with t3:
                fit_temperatures = st.checkbox(
                    "Fit Per-Model Temperature (T)",
                    value=True,
                    key="ens_tune_fit_temp",
                )
                temp_min = st.number_input(
                    "Min Temperature (T)",
                    min_value=0.1,
                    max_value=2.0,
                    value=0.5,
                    step=0.05,
                    format="%.2f",
                    disabled=not fit_temperatures,
                    key="ens_tune_temp_min",
                )
                temp_max = st.number_input(
                    "Max Temperature (T)",
                    min_value=0.5,
                    max_value=5.0,
                    value=2.0,
                    step=0.05,
                    format="%.2f",
                    disabled=not fit_temperatures,
                    key="ens_tune_temp_max",
                )

        chosen = render_model_directory_selector(
            oof_eligible,
            models_registry,
            key_prefix="ens_base_tree",
            include_actions=False,
        )

        fit_clicked = st.button(
            "⚡ Fit Temperatures, Optimize Weights & Save Ensemble",
            type="primary",
            key="ens_fit_submit_btn",
        )

        if fit_clicked:
            clean_name = (
                ens_name_raw.strip()
                .removesuffix(".meta.json")
                .removesuffix(".onnx")
            )
            if not clean_name:
                st.error("Please enter a valid ensemble name.")
                return
            if not clean_name.startswith("ensemble_"):
                clean_name = f"ensemble_{clean_name}"

            if len(chosen) < 2:
                st.warning("Select at least 2 base models to fit an ensemble.")
                return

            if fit_temperatures and temp_max < temp_min:
                st.warning(
                    "Max Temperature (T) must be greater than or equal to Min Temperature (T)."
                )
                return

            with st.spinner(
                f"Aligning OOF predictions and optimizing `{clean_name}`..."
            ):
                try:
                    result = _fit_and_save_ensemble_ui(
                        ensemble_name=clean_name,
                        selected_models=chosen,
                        models_registry=models_registry,
                        use_market_anchor=use_mkt_anchor,
                        beta_max=beta_max,
                        beta_reg_strength=beta_reg_strength,
                        beta_prior=beta_prior,
                        fit_temperatures=fit_temperatures,
                        temp_bounds=(temp_min, temp_max),
                        weight_reg_strength=weight_reg_strength,
                    )
                    st.session_state["last_trained_ensemble"] = result
                    st.session_state["last_trained_ensemble_name"] = clean_name
                    st.session_state[f"tree_chk_{clean_name}"] = True
                    load_oof_evaluation_df.clear()
                    st.rerun()
                except Exception as exc:
                    st.error(f"Ensemble optimization failed: {exc}")

        if "last_trained_ensemble" in st.session_state:
            res = st.session_state["last_trained_ensemble"]
            saved_name = st.session_state.get(
                "last_trained_ensemble_name", "ensemble"
            )
            st.success(
                f"Saved `{saved_name}` across **{res['aligned_races']:,}** aligned"
                " OOF races! It is now available under **`📁 ensemble/`** in the"
                " comparison selector below."
            )
            st.caption(
                f"SLSQP iterations: `{res.get('optimizer_nit', 0)}` — {res.get('optimizer_msg', '')}"
            )
            m_cols = st.columns(5)
            m_cols[0].metric("OOF LogLoss", f"{res['metrics']['LogLoss']:.4f}")
            m_cols[1].metric("OOF NDCG@3", f"{res['metrics']['Mean_NDCG@3']:.4f}")
            m_cols[2].metric(
                "Top-1 Win %", f"{res['metrics']['Top1_Win_Rate'] * 100:.2f}%"
            )
            m_cols[3].metric(
                "Top-3 Place %", f"{res['metrics']['Top3_Place_Rate'] * 100:.2f}%"
            )
            m_cols[4].metric("Market Beta (β)", f"{res['market_beta']:.4f}")

            st.dataframe(
                res["summary_df"], use_container_width=True, hide_index=True
            )


# ---------------------------------------------------------------------------
# Main Streamlit Render View
# ---------------------------------------------------------------------------
def render(db=None):
    st.header("Model Analysis & Universal Evaluation")

    try:
        parquet_dir = get_parquet_dir()
    except EnvironmentError as env_err:
        st.error(f"Configuration error: {env_err}")
        return

    models_registry = discover_exported_models()
    if not models_registry:
        st.warning(
            "No exported models or `.meta.json` sidecars found. Train a model first on the Model Training tab."
        )
        return

    model_names = sorted(models_registry.keys())
    st.session_state.setdefault("live_eval_cache", {})
    st.session_state.setdefault("live_summary_cache", {})

    col_src, col_pq, col_yr = st.columns([1.8, 1.8, 1])
    with col_src:
        eval_source = st.selectbox(
            "Evaluation Data Source",
            options=[
                "Saved OOF Validation Split (Fastest)",
                "Live ONNX Inference on Parquet Dataset",
            ],
            index=0,
        )

    available_parquets = list_available_parquets(parquet_dir)
    selected_pq_name = None
    selected_parquet_path = None
    eval_year = 2026

    with col_pq:
        if eval_source == "Live ONNX Inference on Parquet Dataset":
            selected_pq_name = st.selectbox(
                "Evaluation Parquet File",
                options=available_parquets,
                index=0 if available_parquets else None,
            )
            if selected_pq_name:
                selected_parquet_path = os.path.join(parquet_dir, selected_pq_name)
        else:
            st.text_input(
                "OOF Directory",
                value=os.path.join(get_training_dir(), "oof"),
                disabled=True,
            )

    with col_yr:
        if eval_source == "Live ONNX Inference on Parquet Dataset":
            eval_year = int(
                st.number_input(
                    "Filter Year", min_value=2015, max_value=2026, value=2026, step=1
                )
            )
        else:
            st.text_input(
                "Normalization", value="Per-Race Sum = 1.0", disabled=True
            )

    render_ensemble_builder(models_registry)

    st.subheader("1. Multi-Model Universal Comparison Leaderboard")
    compare_models = render_model_directory_selector(
        model_names, models_registry, key_prefix="tree", include_actions=True
    )

    eval_cache: Dict[str, pd.DataFrame] = {}
    summary_cache: Dict[str, dict] = {}

    if eval_source == "Saved OOF Validation Split (Fastest)":
        for m_name in compare_models:
            m_meta = models_registry[m_name]
            try:
                df_ev = load_oof_evaluation_df(m_name, m_meta)
                if df_ev.empty:
                    continue
                eval_cache[m_name] = df_ev
                summary_cache[m_name] = compute_universal_summary_metrics(
                    df_ev, compute_live_ndcg=False
                )
            except Exception as exc:
                st.warning(f"Could not load OOF data for `{m_name}`: {exc}")

    else:
        btn_col1, btn_col2, status_col = st.columns([1.4, 1.4, 2.2])
        with btn_col1:
            run_and_log_clicked = st.button(
                "🚀 Run Live Inference & Log to CSV",
                type="primary",
                use_container_width=True,
                disabled=(not compare_models or not selected_parquet_path),
            )
        with btn_col2:
            run_only_clicked = st.button(
                "▶️ Run Live Inference Only (No CSV)",
                use_container_width=True,
                disabled=(not compare_models or not selected_parquet_path),
            )
        with status_col:
            st.caption(f"Target CSV: `{get_experiment_log_path()}`")

        if run_and_log_clicked or run_only_clicked:
            csv_records: List[Dict[str, Any]] = []
            progress = st.progress(0, text="Starting live ONNX inference...")

            for idx, m_name in enumerate(compare_models, start=1):
                progress.progress(
                    (idx - 1) / max(len(compare_models), 1),
                    text=f"Running live ONNX inference for `{m_name}` ({idx}/{len(compare_models)})...",
                )
                m_meta = models_registry[m_name]
                try:
                    df_ev = run_live_onnx_inference(
                        model_name=m_name,
                        model_meta=m_meta,
                        parquet_path=selected_parquet_path,
                        eval_year=eval_year,
                    )
                    if df_ev.empty:
                        st.warning(
                            f"No valid evaluation rows found for `{m_name}` in year {eval_year}."
                        )
                        continue

                    summary = compute_universal_summary_metrics(
                        df_ev, compute_live_ndcg=True
                    )
                    cache_key = f"{m_name}::{selected_pq_name}::{eval_year}"
                    st.session_state["live_eval_cache"][cache_key] = df_ev
                    st.session_state["live_summary_cache"][cache_key] = summary

                    sidecar_metrics = (
                        m_meta.get("extra_metadata", {}).get("validation_metrics", {})
                    )
                    arch = _get_model_arch("unknown", m_meta)
                    ndcg_val = (
                        summary["Mean_NDCG@3"]
                        if summary["Mean_NDCG@3"] is not None
                        else sidecar_metrics.get("Mean_NDCG@3")
                    )

                    csv_records.append({
                        "Logged_At_UTC": datetime.now(timezone.utc).isoformat(),
                        "Model_Name": m_name,
                        "Architecture": arch,
                        "Num_Features": _get_num_features(m_meta),
                        "Eval_Dataset": selected_pq_name,
                        "Eval_Year": eval_year,
                        "Evaluated_Races": summary["Evaluated_Races"],
                        "Evaluated_Runners": summary["Evaluated_Runners"],
                        "Mean_NDCG@3": ndcg_val,
                        "MRR": summary["MRR"],
                        "Top1_Win_Pct": summary["Top1_Win_Pct"],
                        "Top1_Top3_Pct": summary["Top1_Top3_Pct"],
                        "Top1_Flat_ROI_Pct": summary["Top1_Flat_ROI_Pct"],
                        "Quinella_Box_Pct": summary["Quinella_Box_Pct"],
                        "Trifecta_Box_Pct": summary["Trifecta_Box_Pct"],
                        "Fav_Agree_Pct": summary["Fav_Agree_Pct"],
                        "Contrarian_Win_Pct": summary["Contrarian_Win_Pct"],
                        "Contrarian_ROI_Pct": summary["Contrarian_ROI_Pct"],
                        "Avg_Top1_Margin_Pct": summary["Avg_Top1_Margin_Pct"],
                        "Race_LogLoss": summary["Race_LogLoss"],
                        "Brier_Score": summary["Brier_Score"],
                        "Calibration_ECE": summary["Calibration_ECE"],
                    })
                except Exception as exc:
                    st.error(f"Live inference failed for `{m_name}`: {exc}")

            progress.progress(1.0, text="Live inference complete!")

            if run_and_log_clicked and csv_records:
                saved_csv_path = upsert_experiment_log(csv_records)
                st.success(
                    f"Recorded {len(csv_records)} model evaluation(s) to `{saved_csv_path}`."
                )

        for m_name in compare_models:
            cache_key = f"{m_name}::{selected_pq_name}::{eval_year}"
            if cache_key in st.session_state["live_eval_cache"]:
                eval_cache[m_name] = st.session_state["live_eval_cache"][cache_key]
                summary_cache[m_name] = st.session_state["live_summary_cache"][cache_key]

        if not eval_cache:
            st.info(
                "Select your models and Parquet dataset above, then click **🚀 Run Live Inference & Log to CSV** to execute inference."
            )

    leaderboard_rows = []
    for m_name in compare_models:
        if m_name not in eval_cache:
            continue
        m_meta = models_registry[m_name]
        summary = summary_cache[m_name]
        sidecar_metrics = (
            m_meta.get("extra_metadata", {}).get("validation_metrics", {})
        )
        arch = _get_model_arch("unknown", m_meta)
        ndcg_val = (
            summary.get("Mean_NDCG@3")
            if summary.get("Mean_NDCG@3") is not None
            else sidecar_metrics.get("Mean_NDCG@3")
        )

        leaderboard_rows.append({
            "Model": m_name,
            "Architecture": arch,
            "Features": _get_num_features(m_meta),
            "Races": summary["Evaluated_Races"],
            "Mean NDCG@3": f"{ndcg_val:.4f}" if pd.notna(ndcg_val) else "N/A",
            "MRR": f"{summary['MRR']:.4f}" if summary["MRR"] is not None else "N/A",
            "Top-1 Win (%)": f"{summary['Top1_Win_Pct']:.2f}%",
            "Top-3 Place (%)": f"{summary['Top1_Top3_Pct']:.2f}%",
            "Flat Win ROI (%)": (
                f"{summary['Top1_Flat_ROI_Pct']:.2f}%"
                if summary["Top1_Flat_ROI_Pct"] is not None
                else "N/A"
            ),
            "Agrees w/ Fav (%)": (
                f"{summary['Fav_Agree_Pct']:.2f}%"
                if summary["Fav_Agree_Pct"] is not None
                else "N/A"
            ),
            "Log-Loss (↓)": f"{summary['Race_LogLoss']:.4f}",
            "Brier Score (↓)": f"{summary['Brier_Score']:.5f}",
            "Calibration ECE (↓)": f"{summary['Calibration_ECE']:.5f}",
        })

    if leaderboard_rows:
        st.dataframe(
            pd.DataFrame(leaderboard_rows),
            use_container_width=True,
            hide_index=True,
        )

    log_csv_path = get_experiment_log_path()
    if os.path.exists(log_csv_path):
        with st.expander("📄 View Saved Experiment Log CSV", expanded=False):
            try:
                log_df = pd.read_csv(log_csv_path)
                st.dataframe(log_df, use_container_width=True, hide_index=True)
            except Exception as err:
                st.warning(f"Could not read experiment log CSV: {err}")

    if not eval_cache:
        return

    st.divider()

    st.subheader("2. Single-Model Deep Dive")
    active_options = list(eval_cache.keys())
    selected_model = st.selectbox(
        "Inspect Model", options=active_options, index=0
    )

    if not selected_model:
        return

    active_meta = models_registry[selected_model]
    active_df = eval_cache[selected_model]
    summary = summary_cache[selected_model]

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Evaluated Races", f"{summary['Evaluated_Races']:,}")
    k2.metric("Top-1 Win Rate", f"{summary['Top1_Win_Pct']:.2f}%")
    k3.metric("Top-1 Place Rate", f"{summary['Top1_Top3_Pct']:.2f}%")
    k4.metric("Race LogLoss", f"{summary['Race_LogLoss']:.4f}")
    k5.metric("Brier Score", f"{summary['Brier_Score']:.5f}")
    k6.metric("Calibration ECE", f"{summary['Calibration_ECE']:.5f}")

    tab_cal, tab_fi, tab_roi, tab_dist = st.tabs([
        "Probability Calibration Check",
        "Feature Importances / Ensemble Weights",
        "EV & Odds ROI Backtest",
        "Score & Probability Distributions",
    ])

    with tab_cal:
        st.markdown("#### Probability Calibration Check (Predicted vs. Actual Win %)")
        cal_table, _, _ = compute_calibration_table(
            active_df, prob_col="race_prob", n_bins=10
        )

        c_chart, c_table = st.columns([1.45, 1.05])
        with c_chart:
            non_empty_cal = cal_table[cal_table["Runners"] > 0]
            fig_cal = go.Figure()
            fig_cal.add_trace(
                go.Scatter(
                    x=non_empty_cal["Bin"].astype(str),
                    y=non_empty_cal["Actual (%)"],
                    mode="lines+markers",
                    name="Actual (%)",
                    line=dict(color="#7ec8ff", width=2.5),
                )
            )
            fig_cal.add_trace(
                go.Scatter(
                    x=non_empty_cal["Bin"].astype(str),
                    y=non_empty_cal["Predicted (%)"],
                    mode="lines+markers",
                    name="Predicted (%)",
                    line=dict(color="#0068c9", width=2.5),
                )
            )
            fig_cal.update_layout(
                height=380,
                margin=dict(l=20, r=20, t=20, b=40),
                yaxis_title="Win Rate (%)",
                xaxis_title="Race-Normalized Probability Bin",
                legend=dict(
                    orientation="h", yanchor="bottom", y=-0.28, xanchor="left", x=0
                ),
            )
            st.plotly_chart(fig_cal, use_container_width=True)

        with c_table:
            display_cal = cal_table[
                ["Bin", "Runners", "Predicted (%)", "Actual (%)"]
            ].copy()
            display_cal["Predicted (%)"] = display_cal["Predicted (%)"].map(
                lambda x: f"{x:.2f}%"
            )
            display_cal["Actual (%)"] = display_cal["Actual (%)"].map(
                lambda x: f"{x:.2f}%"
            )
            st.dataframe(
                display_cal, use_container_width=True, hide_index=True, height=380
            )

    with tab_fi:
        if active_meta.get("model_type") == "ensemble" or "weights" in active_meta:
            st.markdown("#### Ensemble Component Weights & Temperature Scalars")
            weights_map = active_meta.get("weights", {})
            temps_map = active_meta.get("temperatures", {})
            mkt_beta = float(active_meta.get("market_beta", 0.0))

            ens_rows = [
                {
                    "Component": m_name,
                    "Weight": float(w),
                    "Temperature (T)": float(temps_map.get(m_name, 1.0)),
                }
                for m_name, w in weights_map.items()
            ]
            if mkt_beta > 0.0:
                ens_rows.append({
                    "Component": "Market_Implied_Prob (β)",
                    "Weight": mkt_beta,
                    "Temperature (T)": 1.0,
                })
            st.dataframe(
                pd.DataFrame(ens_rows), use_container_width=True, hide_index=True
            )
        else:
            st.markdown("#### Normalized Feature Importance Ranking")
            df_fi = extract_normalized_importances(active_meta)
            if df_fi.empty:
                st.info("No feature importances recorded in this model's sidecar metadata.")
            else:
                top_n = st.slider(
                    "Number of Top Features to Display",
                    min_value=5,
                    max_value=min(50, len(df_fi)),
                    value=min(20, len(df_fi)),
                )
                df_top_fi = df_fi.head(top_n).iloc[::-1]

                col_fi_chart, col_fi_tbl = st.columns([1.4, 1])
                with col_fi_chart:
                    fig_fi = px.bar(
                        df_top_fi,
                        x="Share (%)",
                        y="Feature",
                        orientation="h",
                        text="Share (%)",
                        title=f"Top {top_n} Features ({selected_model})",
                    )
                    fig_fi.update_layout(
                        height=450, margin=dict(l=20, r=20, t=40, b=20)
                    )
                    st.plotly_chart(fig_fi, use_container_width=True)
                with col_fi_tbl:
                    st.dataframe(
                        df_fi, use_container_width=True, hide_index=True, height=450
                    )

    with tab_roi:
        st.markdown("#### Expected Value (`race_prob * Odds`) Betting Simulation")
        if "Odds" not in active_df.columns or active_df["Odds"].isna().all():
            st.info(
                "This dataset/OOF file does not include final `Odds` (e.g., `no_market` dataset). Run Live ONNX Inference on a dataset containing `Odds` to view ROI backtests."
            )
        else:
            ev_table = compute_ev_roi_table(active_df)
            if not ev_table.empty:
                st.dataframe(ev_table, use_container_width=True, hide_index=True)
            else:
                st.info("No runners met the EV thresholds.")

    with tab_dist:
        st.markdown("#### Raw Score vs. Race-Normalized Probability Distribution")
        d_col1, d_col2 = st.columns(2)
        with d_col1:
            fig_raw = px.histogram(
                active_df,
                x="raw_score",
                nbins=60,
                title="Raw Model Output (`raw_score`: Logits or Pointwise Probs)",
            )
            st.plotly_chart(fig_raw, use_container_width=True)
        with d_col2:
            fig_norm = px.histogram(
                active_df,
                x="race_prob",
                nbins=60,
                title="Universal Race-Normalized Probability (`race_prob` in [0, 1])",
            )
            st.plotly_chart(fig_norm, use_container_width=True)


if __name__ == "__main__":
    render()
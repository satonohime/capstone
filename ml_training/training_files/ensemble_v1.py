import argparse
from datetime import datetime, timezone
import glob
import json
import os
import sys
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import log_loss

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
        fit_temperature_scaler,
        get_sidecar_dir,
        get_training_dir,
        race_normalize_scores,
    )
except ModuleNotFoundError:
    from training_utils import (
        align_oof_predictions,
        build_oof_dataframe,
        compute_race_metrics,
        fit_temperature_scaler,
        get_sidecar_dir,
        get_training_dir,
        race_normalize_scores,
    )


def _discover_oof_files(
    oof_dir: str,
    model_names: Optional[List[str]] = None,
    name_filter: Optional[str] = None,
) -> Dict[str, str]:
    """Finds *_oof.parquet files in oof_dir matching explicit names or a substring filter."""
    if model_names:
        paths: Dict[str, str] = {}
        for m in model_names:
            clean = m.removesuffix("_oof.parquet").removesuffix(".onnx")
            candidate = os.path.join(oof_dir, f"{clean}_oof.parquet")
            if not os.path.exists(candidate):
                raise FileNotFoundError(f"OOF file not found: {candidate}")
            paths[clean] = candidate
        return paths

    found: Dict[str, str] = {}
    for path in sorted(glob.glob(os.path.join(oof_dir, "*_oof.parquet"))):
        fname = os.path.basename(path)
        m_name = fname[: -len("_oof.parquet")]
        if m_name.startswith("ensemble_"):
            continue
        if name_filter and name_filter.lower() not in m_name.lower():
            continue
        found[m_name] = path
    return found


def combine_calibrated_log_probs(
    df_meta: pd.DataFrame,
    probs_by_model: Dict[str, np.ndarray],
    temperatures: Dict[str, float],
    weights: Dict[str, float],
    market_beta: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Applies per-model temperature scaling and Benter-style log-linear blending."""
    model_names = list(weights.keys())
    combined_logits = np.zeros(len(df_meta), dtype=np.float64)

    for m_name in model_names:
        w = float(weights[m_name])
        if w <= 0.0:
            continue
        temp = max(float(temperatures.get(m_name, 1.0)), 1e-3)
        p = np.clip(probs_by_model[m_name], 1e-7, 1.0)
        # Temperature-calibrated log-probability
        calibrated_p = race_normalize_scores(
            df_meta, np.log(p) / temp, is_logit=True
        )
        combined_logits += w * np.log(np.clip(calibrated_p, 1e-7, 1.0))

    if market_beta > 0.0 and "Market_Implied_Prob" in df_meta.columns:
        mkt_p = pd.to_numeric(
            df_meta["Market_Implied_Prob"], errors="coerce"
        ).to_numpy(dtype=np.float64)
        valid_mask = np.isfinite(mkt_p) & (mkt_p > 0.0)
        if valid_mask.any():
            safe_mkt = np.where(valid_mask, np.clip(mkt_p, 1e-7, 1.0), 1.0)
            combined_logits = np.where(
                valid_mask,
                combined_logits + float(market_beta) * np.log(safe_mkt),
                combined_logits,
            )

    race_probs = race_normalize_scores(df_meta, combined_logits, is_logit=True)
    return combined_logits.astype(np.float32), race_probs


def fit_benter_ensemble(
    base_df: pd.DataFrame,
    aligned_probs: Dict[str, np.ndarray],
    use_market_anchor: bool = False,
) -> tuple[Dict[str, float], Dict[str, float], float]:
    """Fits per-model temperatures and optimizes simplex weights (+ optional market beta)."""
    model_names = list(aligned_probs.keys())
    y_win = base_df["Label_Win"].to_numpy(dtype=np.int32)

    # Step 1: Fit individual temperature scalar T_m for each base model
    temperatures: Dict[str, float] = {}
    calibrated_log_matrix = np.zeros(
        (len(base_df), len(model_names)), dtype=np.float64
    )

    print("\n--- Step 1: Per-Model Temperature Calibration ---")
    for idx, m_name in enumerate(model_names):
        raw_p = aligned_probs[m_name]
        raw_ll = float(log_loss(y_win, np.clip(raw_p, 1e-7, 1.0 - 1e-7)))
        temp = fit_temperature_scaler(base_df, raw_p)
        temperatures[m_name] = temp

        cal_p = race_normalize_scores(
            base_df, np.log(np.clip(raw_p, 1e-7, 1.0)) / temp, is_logit=True
        )
        cal_ll = float(log_loss(y_win, np.clip(cal_p, 1e-7, 1.0 - 1e-7)))
        calibrated_log_matrix[:, idx] = np.log(np.clip(cal_p, 1e-7, 1.0))
        print(
            f"  {m_name:<42} | T = {temp:.4f} | LogLoss: {raw_ll:.4f} -> {cal_ll:.4f}"
        )

    # Step 2: Optimize non-negative model weights (summing to 1.0) + optional market beta
    has_mkt = (
        use_market_anchor
        and "Market_Implied_Prob" in base_df.columns
        and base_df["Market_Implied_Prob"].notna().any()
    )
    mkt_log = np.zeros(len(base_df), dtype=np.float64)
    if has_mkt:
        mkt_vals = pd.to_numeric(
            base_df["Market_Implied_Prob"], errors="coerce"
        ).fillna(1.0 / 16.0)
        mkt_log = np.log(np.clip(mkt_vals.to_numpy(dtype=np.float64), 1e-7, 1.0))

    n_models = len(model_names)
    init_weights = np.full(n_models, 1.0 / n_models, dtype=np.float64)

    if has_mkt:
        x0 = np.concatenate([init_weights, [0.25]])
        bounds = [(0.0, 1.0)] * n_models + [(0.0, 2.0)]
        constraints = [{"type": "eq", "fun": lambda x: np.sum(x[:n_models]) - 1.0}]

        def _obj(params: np.ndarray) -> float:
            w = params[:n_models]
            beta = params[n_models]
            logits = calibrated_log_matrix @ w + beta * mkt_log
            probs = race_normalize_scores(base_df, logits, is_logit=True)
            return float(
                log_loss(y_win, np.clip(probs.astype(np.float64), 1e-7, 1.0 - 1e-7))
            )
    else:
        x0 = init_weights
        bounds = [(0.0, 1.0)] * n_models
        constraints = [{"type": "eq", "fun": lambda x: np.sum(x) - 1.0}]

        def _obj(params: np.ndarray) -> float:
            logits = calibrated_log_matrix @ params
            probs = race_normalize_scores(base_df, logits, is_logit=True)
            return float(
                log_loss(y_win, np.clip(probs.astype(np.float64), 1e-7, 1.0 - 1e-7))
            )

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
    market_beta = round(float(res.x[n_models]), 5) if has_mkt else 0.0

    print("\n--- Step 2: Optimized Benter Log-Linear Weights ---")
    for m_name, w in weights.items():
        print(f"  {m_name:<42} | weight = {w:.4f}")
    if has_mkt:
        print(f"  {'Market_Implied_Prob (beta)':<42} | beta   = {market_beta:.4f}")

    return temperatures, weights, market_beta


def main():
    parser = argparse.ArgumentParser(
        description="Fit a Benter-style calibrated ensemble from aligned OOF Parquet files."
    )
    parser.add_argument(
        "--name",
        required=True,
        help="Output ensemble model name (e.g., ensemble_market_pedigree_v1)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Explicit list of base model names (matching *_oof.parquet)",
    )
    parser.add_argument(
        "--filter",
        default=None,
        help="Substring filter to auto-discover OOF files (e.g., market_pedigree)",
    )
    parser.add_argument(
        "--use-market-anchor",
        action="store_true",
        help="Include Market_Implied_Prob (beta * log p_mkt) in the log-linear combiner",
    )
    args = parser.parse_args()

    training_dir = get_training_dir()
    sidecar_dir = get_sidecar_dir()
    oof_dir = os.path.join(training_dir, "oof")

    oof_map = _discover_oof_files(
        oof_dir=oof_dir, model_names=args.models, name_filter=args.filter
    )
    if len(oof_map) < 2:
        raise ValueError(
            f"Need at least 2 base models to build an ensemble; found {len(oof_map)}: {list(oof_map.keys())}"
        )

    print(f"Aligning OOF predictions across {len(oof_map)} models...")
    base_df, aligned_probs = align_oof_predictions(oof_map)
    print(
        f"Aligned OOF dataset: {len(base_df):,} runners across {base_df['Race_SK'].nunique():,} races."
    )

    temperatures, weights, market_beta = fit_benter_ensemble(
        base_df=base_df,
        aligned_probs=aligned_probs,
        use_market_anchor=args.use_market_anchor,
    )

    ens_logits, ens_probs = combine_calibrated_log_probs(
        df_meta=base_df,
        probs_by_model=aligned_probs,
        temperatures=temperatures,
        weights=weights,
        market_beta=market_beta,
    )

    val_metrics = compute_race_metrics(base_df, ens_probs)
    print(f"\nEnsemble OOF Metrics -> {val_metrics}")

    # Collect union of features across constituent sidecars for metadata completeness
    union_features: List[str] = []
    for m_name in oof_map:
        sc_candidate = os.path.join(sidecar_dir, f"{m_name}.meta.json")
        if os.path.exists(sc_candidate):
            try:
                with open(sc_candidate, "r", encoding="utf-8") as f:
                    m_sc = json.load(f)
                for feat in m_sc.get("features") or m_sc.get("numeric_features") or []:
                    if feat not in union_features:
                        union_features.append(feat)
            except Exception:
                pass

    os.makedirs(sidecar_dir, exist_ok=True)
    sidecar_path = os.path.join(sidecar_dir, f"{args.name}.meta.json")
    sidecar_payload = {
        "model_name": args.name,
        "model_type": "ensemble",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "num_features": len(union_features),
        "features": union_features,
        "base_models": list(oof_map.keys()),
        "temperatures": temperatures,
        "weights": weights,
        "market_beta": market_beta,
        "extra_metadata": {
            "architecture": "ensemble",
            "validation_metrics": val_metrics,
            "oof_rows": int(len(base_df)),
            "oof_races": int(base_df["Race_SK"].nunique()),
        },
    }
    with open(sidecar_path, "w", encoding="utf-8") as f:
        json.dump(sidecar_payload, f, indent=2)
    print(f"Saved Sidecar -> {sidecar_path}")

    ens_oof_df = build_oof_dataframe(base_df, ens_logits, ens_probs)
    ens_oof_path = os.path.join(oof_dir, f"{args.name}_oof.parquet")
    ens_oof_df.to_parquet(ens_oof_path, index=False)
    print(f"Saved OOF     -> {ens_oof_path}")


if __name__ == "__main__":
    main()
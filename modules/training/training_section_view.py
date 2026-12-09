import json
import os
import subprocess
import sys
import time
from typing import List

import pandas as pd
import pyarrow.parquet as pq
import streamlit as st

from ml_training.training_utils import (
    detect_feature_set_from_parquet,
    get_parquet_dir,
    get_training_dir,
    get_training_files_dir,
    list_available_parquets,
    list_training_files,
)

try:
    from ml_training.training_utils import get_sidecar_dir
except ImportError:
    get_sidecar_dir = None  # type: ignore[assignment]


@st.cache_data(ttl=300, show_spinner=False)
def _inspect_parquet_metadata(parquet_path: str) -> dict:
    """Reads Parquet footer metadata quickly without loading the full table into memory."""
    meta = pq.read_metadata(parquet_path)
    feature_set = detect_feature_set_from_parquet(parquet_path)
    return {
        "Rows": f"{meta.num_rows:,}",
        "Columns": meta.num_columns,
        "Detected Feature Set": feature_set,
    }


def _candidate_sidecar_dirs(output_dir: str) -> List[str]:
    dirs = []
    if get_sidecar_dir is not None:
        try:
            sc_env = get_sidecar_dir()
            if sc_env:
                dirs.append(sc_env)
        except Exception:
            pass
    for fallback in (
        os.path.join(output_dir, "sidecars"),
        os.getenv("MODEL_EXPORT_PATH", ""),
        output_dir,
    ):
        if fallback and fallback not in dirs:
            dirs.append(fallback)
    return [d for d in dirs if os.path.isdir(d)]


def _find_latest_sidecar(sidecar_dirs: List[str], started_after: float) -> dict:
    """Finds the sidecar JSON written during the current training run."""
    candidates: List[str] = []
    for sdir in sidecar_dirs:
        for fname in os.listdir(sdir):
            if fname.endswith(".json"):
                full_path = os.path.join(sdir, fname)
                if os.path.getmtime(full_path) >= started_after - 1.0:
                    candidates.append(full_path)

    if not candidates:
        return {}
    latest_path = max(candidates, key=os.path.getmtime)
    with open(latest_path, "r", encoding="utf-8") as f:
        return json.load(f)


def render(db=None):
    st.header("Model Training")

    try:
        parquet_dir = get_parquet_dir()
        training_files_dir = get_training_files_dir()
        output_dir = get_training_dir()
    except EnvironmentError as env_err:
        st.error(f"Directory configuration error: {env_err}")
        return

    available_parquets = list_available_parquets(parquet_dir)
    available_scripts = list_training_files(training_files_dir)

    if not available_parquets:
        st.error(f"No feature .parquet datasets found in `{parquet_dir}`.")
        return

    if not available_scripts:
        st.error(f"No training scripts found in `{training_files_dir}`.")
        return

    # ------------------------------------------------------------------
    # Step 1: Multi-Dataset Selection
    # ------------------------------------------------------------------
    st.subheader("1. Select Training Datasets")
    select_all = st.checkbox("Select all available Parquet datasets", value=False)

    default_selection = (
        available_parquets if select_all else [available_parquets[0]]
    )
    selected_parquets = st.multiselect(
        "Training Parquet Files",
        options=available_parquets,
        default=default_selection,
        help="Each selected Parquet file will be trained sequentially with its auto-detected feature set.",
    )

    if selected_parquets:
        preview_rows = []
        for pq_name in selected_parquets:
            pq_path = os.path.join(parquet_dir, pq_name)
            info = _inspect_parquet_metadata(pq_path)
            preview_rows.append({"Parquet File": pq_name, **info})

        st.dataframe(
            pd.DataFrame(preview_rows),
            use_container_width=True,
            hide_index=True,
        )

    # ------------------------------------------------------------------
    # Step 2: Training Scripts & Split Configuration
    # ------------------------------------------------------------------
    st.subheader("2. Training Scripts & Split Configuration")
    col_scripts, col_start, col_val = st.columns([2.4, 1, 1])

    base_scripts = [s for s in available_scripts if "ensemble" not in s.lower()]
    if "train_lightgbm.py" in base_scripts:
        default_scripts = ["train_lightgbm.py"]
    elif base_scripts:
        default_scripts = [base_scripts[0]]
    else:
        default_scripts = [available_scripts[0]]

    with col_scripts:
        selected_scripts = st.multiselect(
            "Training Scripts",
            options=available_scripts,
            default=default_scripts,
        )
    with col_start:
        train_start = st.number_input(
            "Train Start Year", min_value=2010, max_value=2025, value=2016, step=1
        )
    with col_val:
        val_year = st.number_input(
            "Validation Year", min_value=2015, max_value=2026, value=2025, step=1
        )

    col_feat, col_suffix = st.columns([1.2, 1.8])
    with col_feat:
        feature_set_override = st.selectbox(
            "Feature Set Mode",
            options=[
                "auto",
                "no_market",
                "no_market_pedigree",
                "standard",
                "market_pedigree",
            ],
            index=0,
            help="'auto' detects the exact tier from each Parquet file's columns.",
        )
    with col_suffix:
        suffix = (
            st.text_input(
                "Optional Model Suffix",
                value="",
                placeholder="e.g., v1 (leave blank for default naming)",
            ).strip()
            or None
        )

    has_softmax = any("softmax" in s.lower() for s in selected_scripts)
    has_tabnet = any("tabnet" in s.lower() for s in selected_scripts)
    epochs = 40
    max_epochs = 60
    batch_size = 128

    if has_softmax or has_tabnet:
        with st.expander(
            "Neural Network Hyperparameters (Softmax / TabNet)", expanded=False
        ):
            n_col1, n_col2, n_col3 = st.columns(3)
            with n_col1:
                epochs = st.number_input(
                    "Softmax Epochs", min_value=5, max_value=200, value=40, step=5
                )
            with n_col2:
                max_epochs = st.number_input(
                    "TabNet Max Epochs", min_value=5, max_value=200, value=60, step=5
                )
            with n_col3:
                batch_size = st.selectbox(
                    "Softmax Race Batch Size", options=[64, 128, 256, 512], index=1
                )

    # ------------------------------------------------------------------
    # Step 3: Batch Execution
    # ------------------------------------------------------------------
    total_runs = len(selected_parquets) * len(selected_scripts)
    if total_runs > 0:
        st.caption(
            f"Ready to run **{total_runs}** training job(s) across "
            f"**{len(selected_parquets)}** dataset(s)."
        )

    if st.button("Train Selected Models", type="primary"):
        if not selected_parquets:
            st.warning("Please select at least one Parquet dataset.")
            return
        if not selected_scripts:
            st.warning("Please select at least one training script.")
            return

        jobs = [
            (pq_name, script_name)
            for pq_name in selected_parquets
            for script_name in selected_scripts
        ]

        progress_bar = st.progress(0.0)
        run_results = []
        sidecar_dirs = _candidate_sidecar_dirs(output_dir)

        with st.status(
            f"Running {len(jobs)} training job(s)...", expanded=True
        ) as status:
            for idx, (pq_name, script_name) in enumerate(jobs, start=1):
                pq_path = os.path.join(parquet_dir, pq_name)
                script_path = os.path.join(training_files_dir, script_name)

                resolved_fset = (
                    detect_feature_set_from_parquet(pq_path)
                    if feature_set_override == "auto"
                    else feature_set_override
                )

                st.write(
                    f"**[{idx}/{len(jobs)}]** Running `{script_name}` on "
                    f"`{pq_name}` (`{resolved_fset}`)..."
                )

                cmd = [
                    sys.executable,
                    script_path,
                    "--parquet",
                    pq_path,
                    "--feature-set",
                    feature_set_override,
                    "--train-start",
                    str(int(train_start)),
                    "--val-year",
                    str(int(val_year)),
                ]
                if suffix:
                    cmd.extend(["--suffix", suffix])
                if "softmax" in script_name.lower():
                    cmd.extend([
                        "--epochs",
                        str(int(epochs)),
                        "--batch-size",
                        str(int(batch_size)),
                    ])
                elif "tabnet" in script_name.lower():
                    cmd.extend(["--max-epochs", str(int(max_epochs))])

                started_at = time.time()
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )

                if proc.returncode == 0:
                    sidecar = _find_latest_sidecar(sidecar_dirs, started_at)
                    val_metrics = sidecar.get("extra_metadata", {}).get(
                        "validation_metrics", {}
                    )
                    model_name = sidecar.get(
                        "model_name",
                        f"{os.path.splitext(script_name)[0]}_{resolved_fset}",
                    )

                    run_results.append({
                        "Model Name": model_name,
                        "Script": script_name,
                        "Dataset": pq_name,
                        "Feature Set": resolved_fset,
                        "Mean NDCG@3": val_metrics.get("Mean_NDCG@3"),
                        "Top-1 Win %": (
                            f"{val_metrics['Top1_Win_Rate'] * 100:.2f}%"
                            if "Top1_Win_Rate" in val_metrics
                            else None
                        ),
                        "Top-3 Place %": (
                            f"{val_metrics['Top3_Place_Rate'] * 100:.2f}%"
                            if "Top3_Place_Rate" in val_metrics
                            else None
                        ),
                        "LogLoss": val_metrics.get("LogLoss"),
                        "Status": "Completed",
                    })
                else:
                    err_msg = (proc.stderr or proc.stdout or "Unknown error").strip()
                    st.error(f"Failed running `{script_name}` on `{pq_name}`:")
                    st.code(err_msg[-2000:], language="text")
                    run_results.append({
                        "Model Name": f"{os.path.splitext(script_name)[0]}_{resolved_fset}",
                        "Script": script_name,
                        "Dataset": pq_name,
                        "Feature Set": resolved_fset,
                        "Mean NDCG@3": None,
                        "Top-1 Win %": None,
                        "Top-3 Place %": None,
                        "LogLoss": None,
                        "Status": "Failed",
                    })

                progress_bar.progress(idx / len(jobs))

            status.update(
                label=f"Finished {len(jobs)} training job(s)!",
                state="complete",
                expanded=False,
            )

        if any(r["Status"] == "Completed" for r in run_results):
            st.cache_data.clear()

        if run_results:
            st.subheader("Training Run Summary")
            st.dataframe(
                pd.DataFrame(run_results),
                use_container_width=True,
                hide_index=True,
            )


if __name__ == "__main__":
    render()
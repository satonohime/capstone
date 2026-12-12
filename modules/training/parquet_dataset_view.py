import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import pyarrow.parquet as pq
import streamlit as st

# Optional training_utils import for feature-set detection & sanitization
_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, ".."))
for _p in (_CURRENT_DIR, _PROJECT_ROOT, os.getenv("ML_TRAINING_DIR")):
    if _p and os.path.exists(os.path.join(_p, "training_utils.py")):
        if _p not in sys.path:
            sys.path.insert(0, _p)
        break

try:
    from ml_training.training_utils import (
        detect_feature_set_from_parquet,
        get_feature_columns,
        sanitize_feature_dataframe,
    )
except ModuleNotFoundError:
    try:
        from training_utils import (
            detect_feature_set_from_parquet,
            get_feature_columns,
            sanitize_feature_dataframe,
        )
    except ModuleNotFoundError:
        detect_feature_set_from_parquet = None
        get_feature_columns = None
        sanitize_feature_dataframe = None


DATASET_PROFILES = {
    "Standard (Market Features)": "standard",
    "Market-Blind (No Market Features)": "no_market",
    "Market + Pedigree Stats": "market_pedigree",
    "Market-Blind + Pedigree Stats": "no_market_pedigree",
}


def normalize_parquet_filename(raw_name: str) -> str:
    """Sanitizes a user-provided filename and ensures a single .parquet suffix."""
    base = os.path.basename(raw_name.strip())
    if not base:
        return ""
    if base.lower().endswith(".parquet"):
        base = base[:-8]
    # Replace unsafe characters with underscores while keeping letters, numbers, -, and _
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    if not safe_stem:
        return ""
    return f"{safe_stem}.parquet"


def get_parquet_files() -> tuple[str | None, list[str]]:
    """Returns (parquet_dir, sorted_parquet_filenames) from PARQUET_DIR."""
    parquet_dir = os.getenv("PARQUET_DIR")
    if not parquet_dir or not os.path.isdir(parquet_dir):
        return parquet_dir, []

    files = sorted(
        f
        for f in os.listdir(parquet_dir)
        if os.path.isfile(os.path.join(parquet_dir, f))
        and f.lower().endswith(".parquet")
        and not f.lower().endswith("_oof.parquet")
    )
    return parquet_dir, files


def run_external_script(
    script_path: str, extra_args: list[str] | None = None
) -> bool:
    """Executes an external script and mirrors terminal output line-by-line in real time."""
    abs_script_path = os.path.abspath(script_path)
    if not os.path.isfile(abs_script_path):
        st.error(f"Script file not found: `{os.path.basename(abs_script_path)}`")
        return False

    script_name = os.path.basename(abs_script_path)
    workspace_root = os.getcwd()

    st.subheader(f"Terminal Output: `{script_name}`")
    status_placeholder = st.empty()
    status_placeholder.info(f"Running `{script_name}`...")

    output_container = st.empty()
    log_lines = []

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    pythonpath_entries = [
        p
        for p in (workspace_root, env.get("ML_TRAINING_DIR"), env.get("PYTHONPATH"))
        if p
    ]
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(pythonpath_entries))

    cmd = [sys.executable, "-u", abs_script_path]
    if extra_args:
        cmd.extend(extra_args)

    try:
        process = subprocess.Popen(
            cmd,
            cwd=workspace_root,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )

        with process.stdout:
            for line in iter(process.stdout.readline, ""):
                log_lines.append(line)
                output_container.code("".join(log_lines), language="bash")

        return_code = process.wait()

        if return_code == 0:
            status_placeholder.success(f"Successfully executed `{script_name}`!")
            return True

        status_placeholder.error(
            f"`{script_name}` failed with exit code {return_code}"
        )
        return False

    except Exception as e:
        status_placeholder.error(f"Execution error: {e}")
        return False


def render_data_pipeline_actions():
    """Renders warehouse update, dataset feature profile selector, year range, and execution triggers."""
    st.subheader("Data Pipeline")

    col_profile, col_start, col_end, col_name = st.columns(
        [2.8, 1.1, 1.1, 3.0], gap="small"
    )
    with col_profile:
        selected_profile_label = st.selectbox(
            "Dataset Feature Profile",
            options=list(DATASET_PROFILES.keys()),
            help="Select whether to include market odds/popularity and pedigree lineage features",
            key="ops_extract_dataset_profile",
        )
    with col_start:
        start_year = st.number_input(
            "Start Year",
            min_value=2000,
            max_value=2026,
            value=2016,
            step=1,
            key="ops_extract_start_year",
        )
    with col_end:
        end_year = st.number_input(
            "End Year",
            min_value=2000,
            max_value=2026,
            value=2026,
            step=1,
            key="ops_extract_end_year",
        )
    with col_name:
        raw_filename = st.text_input(
            "Output Parquet Name (Optional)",
            value="",
            placeholder="e.g. no_market_pedigree_v2",
            help="Leave blank to use extraction.py's default filename. .parquet is added automatically.",
            key="ops_extract_output_name",
        )

    normalized_name = normalize_parquet_filename(raw_filename)
    if raw_filename.strip() and normalized_name:
        st.caption(f"Will save as: `{normalized_name}`")
    elif raw_filename.strip() and not normalized_name:
        st.caption("Filename contained only invalid characters; default name will be used.")

    col_wh, col_ext, _ = st.columns([1.5, 1.5, 7], gap="small")
    with col_wh:
        update_clicked = st.button(
            "Update Warehouse", key="ops_update_warehouse_btn"
        )
    with col_ext:
        extract_clicked = st.button(
            "Run Extraction", key="ops_run_extraction_btn"
        )

    if update_clicked:
        if run_external_script("./modules/training/update_warehouse.py"):
            st.cache_data.clear()

    if extract_clicked:
        if start_year > end_year:
            st.error("`Start Year` cannot be greater than `End Year`.")
            return

        parquet_dir = os.getenv("PARQUET_DIR")
        if not parquet_dir:
            st.warning("Environment variable `PARQUET_DIR` is not set.")
        else:
            dataset_type = DATASET_PROFILES[selected_profile_label]
            extraction_script = os.path.join(parquet_dir, "extraction.py")
            extra_args = [
                "--dataset-type",
                dataset_type,
                "--start-year",
                str(int(start_year)),
                "--end-year",
                str(int(end_year)),
            ]
            if normalized_name:
                extra_args.extend(["--filename", normalized_name])

            succeeded = run_external_script(
                extraction_script,
                extra_args=extra_args,
            )
            if succeeded:
                st.cache_data.clear()


@st.cache_data(ttl=300)
def load_parquet_preview(
    file_path: str, file_mtime: float, max_rows: int
) -> tuple[pd.DataFrame, dict]:
    """Reads Parquet metadata and a row slice without loading massive datasets into memory."""
    parquet_file = pq.ParquetFile(file_path)
    meta = parquet_file.metadata
    file_size_mb = os.path.getsize(file_path) / (1024 * 1024)

    info = {
        "num_rows": meta.num_rows,
        "num_columns": meta.num_columns,
        "num_row_groups": meta.num_row_groups,
        "size_mb": file_size_mb,
    }

    batches = []
    rows_collected = 0
    for batch in parquet_file.iter_batches(batch_size=min(max_rows, 50_000)):
        batches.append(batch.to_pandas())
        rows_collected += batch.num_rows
        if rows_collected >= max_rows:
            break

    df = (
        pd.concat(batches, ignore_index=True).head(max_rows)
        if batches
        else pd.DataFrame()
    )
    return df, info


@st.cache_data(ttl=300, show_spinner="Computing feature correlations...")
def compute_parquet_correlations(
    file_path: str, file_mtime: float, method: str, sample_rows: int
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Computes feature-to-feature and feature-to-target correlation matrices."""
    df = pd.read_parquet(file_path)
    if sample_rows > 0 and len(df) > sample_rows:
        df = df.sample(n=sample_rows, random_state=42)

    feature_cols: list[str] = []
    if detect_feature_set_from_parquet and get_feature_columns:
        try:
            fset = detect_feature_set_from_parquet(file_path)
            feature_cols = [c for c in get_feature_columns(fset) if c in df.columns]
        except Exception:
            feature_cols = []

    if not feature_cols:
        exclude = {
            "Race_SK",
            "Race_Year",
            "Gate_No",
            "Label_Win",
            "Label_Top3",
            "Target_Finish_Rank",
        }
        feature_cols = [
            c
            for c in df.select_dtypes(include=[np.number]).columns
            if c not in exclude
        ]

    if sanitize_feature_dataframe and feature_cols:
        df = sanitize_feature_dataframe(df, feature_cols)

    X = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    corr_mat = X.corr(method=method)

    targets = [c for c in ("Label_Win", "Odds", "Ninki") if c in df.columns]
    target_corr = pd.DataFrame()
    if targets and not X.empty:
        target_corr = pd.DataFrame({
            t: X.corrwith(pd.to_numeric(df[t], errors="coerce"), method=method)
            for t in targets
        }).sort_values(by=targets[0], key=lambda s: s.abs(), ascending=False)

    return corr_mat, target_corr, feature_cols


def render_parquet_viewer():
    """Renders the Parquet dataset inspector driven by PARQUET_DIR."""
    st.subheader("Parquet Datasets")

    parquet_dir, parquet_files = get_parquet_files()
    if not parquet_dir:
        st.warning("Environment variable `PARQUET_DIR` is not set.")
        return

    if not os.path.isdir(parquet_dir):
        st.warning("Configured `PARQUET_DIR` does not exist.")
        return

    if not parquet_files:
        st.info("No `.parquet` files found in `PARQUET_DIR`.")
        return

    col_select, col_rows = st.columns([3, 1])
    with col_select:
        selected_parquet = st.selectbox(
            "Select Parquet File",
            options=parquet_files,
            help="Showing .parquet files in PARQUET_DIR",
            key="ops_select_viewer_parquet",
        )
    with col_rows:
        preview_rows = st.number_input(
            "Preview Rows",
            min_value=10,
            max_value=50_000,
            value=500,
            step=100,
            key="ops_viewer_preview_rows",
        )

    selected_path = os.path.join(parquet_dir, selected_parquet)

    try:
        file_mtime = os.path.getmtime(selected_path)
        df_preview, info = load_parquet_preview(
            selected_path, file_mtime, int(preview_rows)
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Rows", f"{info['num_rows']:,}")
        m2.metric("Columns", info["num_columns"])
        m3.metric("File Size", f"{info['size_mb']:.2f} MB")
        m4.metric("Row Groups", info["num_row_groups"])

        tab_data, tab_schema, tab_corr = st.tabs(
            ["Data Preview", "Column Schema & Nulls", "Feature Correlations"]
        )

        with tab_data:
            st.dataframe(df_preview, use_container_width=True)

        with tab_schema:
            schema_df = pd.DataFrame({
                "Column": df_preview.columns,
                "Dtype": [str(dtype) for dtype in df_preview.dtypes],
                "Nulls (Preview)": df_preview.isna().sum().values,
                "Sample Value": [
                    str(df_preview[col].dropna().iloc[0])
                    if not df_preview[col].dropna().empty
                    else None
                    for col in df_preview.columns
                ],
            })
            st.dataframe(schema_df, use_container_width=True, hide_index=True)

        with tab_corr:
            c1, c2, c3 = st.columns([1.2, 1.8, 1.4])
            with c1:
                corr_method = st.radio(
                    "Correlation Method",
                    options=["spearman", "pearson"],
                    horizontal=True,
                    key="ops_corr_method",
                )
            with c2:
                corr_thresh = st.slider(
                    "High-Correlation Threshold (|r|)",
                    min_value=0.50,
                    max_value=0.99,
                    value=0.80,
                    step=0.05,
                    key="ops_corr_thresh",
                )
            with c3:
                sample_rows = st.number_input(
                    "Max Rows (0 = Full File)",
                    min_value=0,
                    max_value=500_000,
                    value=100_000,
                    step=25_000,
                    key="ops_corr_sample_rows",
                )

            if st.button("Compute Correlations", type="primary", key="ops_corr_run_btn"):
                st.session_state["ops_corr_ready_key"] = (
                    selected_path,
                    file_mtime,
                    corr_method,
                    int(sample_rows),
                )

            ready_key = st.session_state.get("ops_corr_ready_key")
            current_key = (selected_path, file_mtime, corr_method, int(sample_rows))

            if ready_key == current_key:
                corr_mat, target_corr, fcols = compute_parquet_correlations(
                    selected_path, file_mtime, corr_method, int(sample_rows)
                )

                if corr_mat.empty:
                    st.info("No numeric feature columns available for correlation.")
                else:
                    st.caption(f"Evaluated **{len(fcols)}** feature columns using `{corr_method}` correlation.")
                    fig = px.imshow(
                        corr_mat,
                        color_continuous_scale="RdBu_r",
                        zmin=-1,
                        zmax=1,
                        aspect="auto",
                        height=650,
                        title=f"Feature Correlation Matrix ({corr_method.title()})",
                    )
                    st.plotly_chart(fig, use_container_width=True)

                    mask = np.triu(np.ones(corr_mat.shape, dtype=bool), k=1)
                    pairs_df = (
                        corr_mat.where(mask)
                        .stack()
                        .rename("r")
                        .reset_index()
                        .rename(columns={"level_0": "Feature A", "level_1": "Feature B"})
                    )
                    pairs_df["|r|"] = pairs_df["r"].abs()
                    flagged = pairs_df[pairs_df["|r|"] >= corr_thresh].sort_values(
                        "|r|", ascending=False
                    )

                    col_pairs, col_targets = st.columns([1.3, 1.0])
                    with col_pairs:
                        st.markdown(f"**Pairs with `|r| >= {corr_thresh:.2f}` ({len(flagged)})**")
                        st.dataframe(
                            flagged.round(4), use_container_width=True, hide_index=True
                        )
                    with col_targets:
                        if not target_corr.empty:
                            st.markdown("**Correlation with Targets**")
                            st.dataframe(
                                target_corr.round(4), use_container_width=True
                            )
            else:
                st.info("Click **Compute Correlations** to analyze the selected Parquet file.")

    except Exception as e:
        st.error(f"Failed to read `{selected_parquet}`: {e}")


@st.fragment
def render(db=None):
    st.header("Data Pipeline & Parquet Datasets")

    render_data_pipeline_actions()

    st.divider()

    render_parquet_viewer()
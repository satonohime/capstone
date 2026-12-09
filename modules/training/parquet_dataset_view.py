import os
import subprocess
import sys

import pandas as pd
import pyarrow.parquet as pq
import streamlit as st


DATASET_PROFILES = {
    "Standard (Market Features)": "standard",
    "Market-Blind (No Market Features)": "no_market",
    "Market + Pedigree Stats": "market_pedigree",
    "Market-Blind + Pedigree Stats": "no_market_pedigree",
}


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

    col_profile, col_start, col_end, _ = st.columns(
        [3.0, 1.2, 1.2, 4.6], gap="small"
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
            succeeded = run_external_script(
                extraction_script,
                extra_args=[
                    "--dataset-type",
                    dataset_type,
                    "--start-year",
                    str(int(start_year)),
                    "--end-year",
                    str(int(end_year)),
                ],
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

        tab_data, tab_schema = st.tabs(["Data Preview", "Column Schema & Nulls"])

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

    except Exception as e:
        st.error(f"Failed to read `{selected_parquet}`: {e}")


@st.fragment
def render(db=None):
    st.header("Data Pipeline & Parquet Datasets")

    render_data_pipeline_actions()

    st.divider()

    render_parquet_viewer()
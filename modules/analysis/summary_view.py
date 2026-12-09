import os
import sys
from typing import Any, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from sqlalchemy import text
from sqlalchemy.engine import Engine

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, ".."))
for _p in (_CURRENT_DIR, _PROJECT_ROOT, os.getenv("ML_TRAINING_DIR")):
    if _p and os.path.exists(os.path.join(_p, "training_utils.py")):
        if _p not in sys.path:
            sys.path.insert(0, _p)
        break

try:
    from ml_training.training_utils import get_experiment_log_path
except Exception:
    try:
        from training_utils import get_experiment_log_path
    except Exception:
        get_experiment_log_path = None  # type: ignore[assignment]


# Exact CSV column names -> Dashboard display headers
METRIC_DISPLAY_NAMES = {
    "Top1_Win_Pct": "Top-1 Win (%)",
    "Top1_Top3_Pct": "Top-3 Place (%)",
    "Top1_Flat_ROI_Pct": "Flat Win ROI (%)",
    "Quinella_Box_Pct": "Quinella Box (%)",
    "Trifecta_Box_Pct": "Trifecta Box (%)",
    "Fav_Agree_Pct": "Agrees w/ Fav (%)",
    "Contrarian_Win_Pct": "Contrarian Win (%)",
    "Contrarian_ROI_Pct": "Contrarian ROI (%)",
    "Mean_NDCG@3": "Mean NDCG@3",
    "MRR": "MRR",
    "Avg_Top1_Margin_Pct": "Top-1 Margin (%)",
    "Race_LogLoss": "Log-Loss (↓)",
    "Brier_Score": "Brier Score (↓)",
    "Calibration_ECE": "Calibration ECE (↓)",
}

LOWER_IS_BETTER_COLS = {"Log-Loss (↓)", "Brier Score (↓)", "Calibration ECE (↓)"}
FIVE_DECIMAL_COLS = {"Brier_Score", "Calibration_ECE"}
FOUR_DECIMAL_COLS = {"Race_LogLoss", "Mean_NDCG@3", "MRR"}
DM_RANK_CANDIDATES = ["DMJyuni", "DM_Jyuni", "DM_Rank", "Mining_Rank"]


def _infer_feature_set(model_name: str, dataset_name: str = "") -> str:
    combined = f"{model_name} {dataset_name}".lower()
    if "no_market_pedigree" in combined:
        return "no_market_pedigree"
    if "market_pedigree" in combined:
        return "market_pedigree"
    if "no_market" in combined:
        return "no_market"
    if "standard" in combined:
        return "standard"
    return "other"


@st.cache_data(ttl=600)
def _resolve_dm_rank_column(_db: Engine) -> Optional[str]:
    """Finds the Data Mining rank column name in [dbo].[Fact_Results] if present."""
    query = text("""
        SELECT COLUMN_NAME
        FROM INFORMATION_SCHEMA.COLUMNS
        WHERE TABLE_SCHEMA = 'dbo'
          AND TABLE_NAME = 'Fact_Results';
    """)
    with _db.connect() as conn:
        cols_df = pd.read_sql(query, conn)

    available = {str(c).lower(): str(c) for c in cols_df["COLUMN_NAME"].tolist()}
    for candidate in DM_RANK_CANDIDATES:
        if candidate.lower() in available:
            return available[candidate.lower()]
    return None


@st.cache_data(ttl=300)
def _fetch_jra_favorite_baseline(
    _db: Engine, start_year: int, end_year: int
) -> pd.DataFrame:
    """Queries actual JRA starting favorite performance per flat race for the given year range."""
    query = text("""
        WITH StartingFav AS (
            SELECT 
                f.Race_SK,
                f.KakuteiJyuni,
                f.Odds,
                ROW_NUMBER() OVER (
                    PARTITION BY f.Race_SK 
                    ORDER BY f.Ninki ASC, f.Odds ASC
                ) AS rn
            FROM [dbo].[Fact_Results] f
            INNER JOIN [dbo].[Dim_Race] r ON f.Race_SK = r.Race_SK
            WHERE TRY_CAST(r.Year AS INT) BETWEEN :start_year AND :end_year
              AND TRY_CAST(r.SyussoTosu AS INT) > 0
              AND TRY_CAST(r.TrackCd AS INT) BETWEEN 10 AND 29
              AND f.KakuteiJyuni > 0
              AND f.Ninki > 0
        )
        SELECT 
            COUNT(*)                                                                               AS Total_Races,
            CAST(AVG(CASE WHEN KakuteiJyuni = 1 THEN 100.0 ELSE 0.0 END) AS DECIMAL(6, 2))         AS Fav_Win_Rate_Pct,
            CAST(AVG(CASE WHEN KakuteiJyuni <= 3 THEN 100.0 ELSE 0.0 END) AS DECIMAL(6, 2))        AS Fav_Top3_Rate_Pct,
            CAST(AVG(CASE WHEN KakuteiJyuni = 1 THEN Odds * 100.0 ELSE 0.0 END) AS DECIMAL(7, 2)) AS Fav_Flat_Win_ROI_Pct
        FROM StartingFav
        WHERE rn = 1;
    """)
    with _db.connect() as conn:
        return pd.read_sql(
            query,
            conn,
            params={"start_year": int(start_year), "end_year": int(end_year)},
        )


@st.cache_data(ttl=300)
def _fetch_jra_datamining_baseline(
    _db: Engine, start_year: int, end_year: int, dm_col: str
) -> pd.DataFrame:
    """Queries JRA-VAN Data Mining #1 starting pick performance per flat race for the given year range."""
    safe_col = dm_col.replace("]", "]]")
    query = text(f"""
        WITH StartingDM AS (
            SELECT 
                f.Race_SK,
                f.KakuteiJyuni,
                f.Odds,
                f.Ninki,
                ROW_NUMBER() OVER (
                    PARTITION BY f.Race_SK 
                    ORDER BY TRY_CAST(f.[{safe_col}] AS INT) ASC, f.Ninki ASC
                ) AS rn
            FROM [dbo].[Fact_Results] f
            INNER JOIN [dbo].[Dim_Race] r ON f.Race_SK = r.Race_SK
            WHERE TRY_CAST(r.Year AS INT) BETWEEN :start_year AND :end_year
              AND TRY_CAST(r.SyussoTosu AS INT) > 0
              AND TRY_CAST(r.TrackCd AS INT) BETWEEN 10 AND 29
              AND f.KakuteiJyuni > 0
              AND TRY_CAST(f.[{safe_col}] AS INT) > 0
        )
        SELECT 
            COUNT(*)                                                                                                       AS Total_Races,
            CAST(AVG(CASE WHEN KakuteiJyuni = 1 THEN 100.0 ELSE 0.0 END) AS DECIMAL(6, 2))                                 AS DM_Win_Rate_Pct,
            CAST(AVG(CASE WHEN KakuteiJyuni <= 3 THEN 100.0 ELSE 0.0 END) AS DECIMAL(6, 2))                                AS DM_Top3_Rate_Pct,
            CAST(AVG(CASE WHEN KakuteiJyuni = 1 THEN Odds * 100.0 ELSE 0.0 END) AS DECIMAL(7, 2))                        AS DM_Flat_Win_ROI_Pct,
            CAST(AVG(CASE WHEN Ninki = 1 THEN 100.0 ELSE 0.0 END) AS DECIMAL(6, 2))                                        AS DM_Fav_Agree_Pct,
            CAST(AVG(CASE WHEN Ninki > 1 THEN CASE WHEN KakuteiJyuni = 1 THEN 100.0 ELSE 0.0 END END) AS DECIMAL(6, 2))    AS DM_Contrarian_Win_Rate_Pct,
            CAST(AVG(CASE WHEN Ninki > 1 THEN CASE WHEN KakuteiJyuni = 1 THEN Odds * 100.0 ELSE 0.0 END END) AS DECIMAL(7, 2)) AS DM_Contrarian_ROI_Pct
        FROM StartingDM
        WHERE rn = 1;
    """)
    with _db.connect() as conn:
        return pd.read_sql(
            query,
            conn,
            params={"start_year": int(start_year), "end_year": int(end_year)},
        )


def _load_evaluations_csv() -> Tuple[str, pd.DataFrame]:
    """Loads logged model evaluations using get_experiment_log_path() first, then fallbacks."""
    candidate_paths: List[str] = []
    if get_experiment_log_path is not None:
        try:
            exp_log = get_experiment_log_path()
            if exp_log:
                candidate_paths.append(exp_log)
        except Exception:
            pass

    stats_dir = os.getenv("STATS_EXPORT_PATH", "./stats")
    for fallback in (
        os.path.join(stats_dir, "evaluations.csv"),
        os.path.join(stats_dir, "experiment_log.csv"),
    ):
        if fallback not in candidate_paths:
            candidate_paths.append(fallback)

    for csv_path in candidate_paths:
        if os.path.isfile(csv_path) and os.path.getsize(csv_path) > 0:
            df = pd.read_csv(csv_path)
            if "Model_Name" in df.columns:
                df = df[
                    df["Model_Name"].notna()
                    & (df["Model_Name"].astype(str).str.strip() != "")
                ].copy()
            if not df.empty:
                return csv_path, df

    return candidate_paths[0] if candidate_paths else "./stats/evaluations.csv", pd.DataFrame()


def _render_model_filters(
    model_rows_df: pd.DataFrame, total_before_filter: int
) -> pd.DataFrame:
    """Renders filter controls for logged model rows and returns the filtered subset."""
    if model_rows_df.empty:
        return model_rows_df

    work_df = model_rows_df.copy()
    work_df["_feature_set"] = [
        _infer_feature_set(
            str(row.get("Model_Name", "")),
            str(row.get("Eval_Dataset", "")),
        )
        for _, row in work_df.iterrows()
    ]

    with st.expander("Filter Model Comparisons", expanded=True):
        c1, c2, c3 = st.columns([1.4, 1.4, 1.6])

        with c1:
            arch_options = (
                sorted(
                    work_df["Architecture"]
                    .dropna()
                    .astype(str)
                    .replace("", "unknown")
                    .unique()
                    .tolist()
                )
                if "Architecture" in work_df.columns
                else []
            )
            selected_archs = st.multiselect(
                "Architecture",
                options=arch_options,
                default=arch_options,
                key="summary_filter_arch",
            )

        with c2:
            fset_options = sorted(
                work_df["_feature_set"].dropna().astype(str).unique().tolist()
            )
            selected_fsets = st.multiselect(
                "Feature Set",
                options=fset_options,
                default=fset_options,
                key="summary_filter_fset",
            )

        with c3:
            ds_options = (
                sorted(
                    work_df["Eval_Dataset"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )
                if "Eval_Dataset" in work_df.columns
                else []
            )
            selected_datasets = st.multiselect(
                "Evaluation Dataset",
                options=ds_options,
                default=ds_options,
                key="summary_filter_dataset",
            )

        c4, c5, c6 = st.columns([1.8, 1.2, 0.8])
        with c4:
            name_query = (
                st.text_input(
                    "Model Name Contains",
                    value="",
                    placeholder="e.g., v2, ensemble, no_market_pedigree",
                    key="summary_filter_name",
                )
                .strip()
                .lower()
            )

        with c5:
            if (
                "Evaluated_Races" in work_df.columns
                and work_df["Evaluated_Races"].notna().any()
            ):
                max_races = int(
                    pd.to_numeric(
                        work_df["Evaluated_Races"], errors="coerce"
                    ).max()
                )
                min_races = st.number_input(
                    "Min Races",
                    min_value=0,
                    max_value=max(max_races, 0),
                    value=0,
                    step=50,
                    key="summary_filter_min_races",
                )
            else:
                min_races = 0

        with c6:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            if st.button(
                "Reset", use_container_width=True, key="summary_filter_reset"
            ):
                for k in (
                    "summary_filter_arch",
                    "summary_filter_fset",
                    "summary_filter_dataset",
                    "summary_filter_name",
                    "summary_filter_min_races",
                ):
                    st.session_state.pop(k, None)
                st.rerun()

    mask = pd.Series(True, index=work_df.index)

    if "Architecture" in work_df.columns and arch_options:
        arch_col = work_df["Architecture"].fillna("unknown").astype(str)
        mask &= arch_col.isin(selected_archs)

    if fset_options:
        mask &= work_df["_feature_set"].astype(str).isin(selected_fsets)

    if "Eval_Dataset" in work_df.columns and ds_options:
        mask &= work_df["Eval_Dataset"].astype(str).isin(selected_datasets)

    if name_query and "Model_Name" in work_df.columns:
        mask &= (
            work_df["Model_Name"]
            .astype(str)
            .str.lower()
            .str.contains(name_query, regex=False)
        )

    if "Evaluated_Races" in work_df.columns and min_races > 0:
        races_num = pd.to_numeric(
            work_df["Evaluated_Races"], errors="coerce"
        ).fillna(0)
        mask &= races_num >= min_races

    out_df = work_df[mask].drop(columns=["_feature_set"]).reset_index(drop=True)
    st.caption(
        f"Showing **{len(out_df)}** of **{total_before_filter}** model entries."
    )
    return out_df


def _highlight_columns(
    df: pd.DataFrame, numeric_cols: List[str], use_best_direction: bool
):
    """Applies green highlight to the best value when at least 2 entries exist in a column."""
    def style_series(col: pd.Series) -> List[str]:
        if col.name not in numeric_cols:
            return [""] * len(col)
        valid = pd.to_numeric(col, errors="coerce")
        if valid.count() < 2:
            return [""] * len(col)

        if use_best_direction and col.name in LOWER_IS_BETTER_COLS:
            target_val = valid.min()
        else:
            target_val = valid.max()

        return [
            "background-color: rgba(46, 160, 67, 0.32); color: #ffffff; font-weight: 700;"
            if pd.notna(v) and np.isclose(v, target_val, rtol=1e-6, atol=1e-8)
            else ""
            for v in valid
        ]

    return df.style.apply(style_series, axis=0)


@st.fragment
def render(db: Optional[Engine] = None):
    st.header("Evaluation Summary & Benchmark Comparison")
    st.caption(
        "Compares logged base models and ensembles against actual JRA public-favorite (`Ninki = 1`) "
        "and JRA-VAN Data Mining (`DMJyuni = 1`) flat-race baselines queried from the warehouse."
    )

    c1, c2, c3, c4 = st.columns([1.2, 1.2, 2.2, 2.4])
    with c1:
        start_year = st.number_input(
            "Start Year",
            min_value=2000,
            max_value=2026,
            value=2026,
            step=1,
            key="summary_start_year",
        )
    with c2:
        end_year = st.number_input(
            "End Year",
            min_value=2000,
            max_value=2026,
            value=2026,
            step=1,
            key="summary_end_year",
        )
    with c3:
        dedupe_latest = st.checkbox(
            "Keep only latest run per model",
            value=True,
            key="summary_dedupe_latest",
            help="Shows the most recent evaluation row for each model within the selected year range.",
        )
    with c4:
        best_direction_highlight = st.checkbox(
            "Highlight lowest Log-Loss / Brier / ECE",
            value=True,
            key="summary_best_direction",
            help="When checked, highlights the lowest error for Log-Loss, Brier Score, and Calibration ECE.",
        )

    if start_year > end_year:
        st.error("`Start Year` cannot be greater than `End Year`.")
        return

    # 1. Warehouse Baselines (Public Favorite & JRA-VAN Data Mining #1)
    st.subheader(
        f"1. Warehouse Flat-Race Ground-Truth Baselines ({int(start_year)}–{int(end_year)})"
    )
    reference_rows: List[dict[str, Any]] = []

    if db is None:
        st.error("Database connection (`db`) was not passed to `summary_view.render(db)`.")
    else:
        try:
            fav_df = _fetch_jra_favorite_baseline(db, int(start_year), int(end_year))
            dm_col = _resolve_dm_rank_column(db)
            dm_df = (
                _fetch_jra_datamining_baseline(db, int(start_year), int(end_year), dm_col)
                if dm_col
                else pd.DataFrame()
            )

            has_fav = not fav_df.empty and int(fav_df.iloc[0]["Total_Races"] or 0) > 0
            has_dm = not dm_df.empty and int(dm_df.iloc[0]["Total_Races"] or 0) > 0

            if has_fav:
                frow = fav_df.iloc[0]
                fav_races = int(frow["Total_Races"])
                fav_win = float(frow["Fav_Win_Rate_Pct"])
                fav_top3 = float(frow["Fav_Top3_Rate_Pct"])
                fav_roi = float(frow["Fav_Flat_Win_ROI_Pct"])

                st.markdown("**Public Consensus (`Ninki = 1`)**")
                b1, b2, b3, b4 = st.columns(4)
                b1.metric("Completed Flat Races", f"{fav_races:,}")
                b2.metric("Favorite Win Rate", f"{fav_win:.2f}%")
                b3.metric("Favorite Top-3 Rate", f"{fav_top3:.2f}%")
                b4.metric("Favorite Flat Win ROI", f"{fav_roi:.2f}%")

                reference_rows.append({
                    "Model_Name": "★ Public Favorite (Ninki = 1)",
                    "Architecture": "Market Baseline",
                    "Eval_Dataset": "Fact_Results (Warehouse)",
                    "Evaluated_Races": fav_races,
                    "Top1_Win_Pct": fav_win,
                    "Top1_Top3_Pct": fav_top3,
                    "Top1_Flat_ROI_Pct": fav_roi,
                    "Fav_Agree_Pct": 100.0,
                })
            else:
                st.warning(
                    f"No completed flat `Ninki = 1` race records found in `Fact_Results` for {start_year}–{end_year}."
                )

            if has_dm and dm_col:
                drow = dm_df.iloc[0]
                dm_races = int(drow["Total_Races"])
                dm_win = float(drow["DM_Win_Rate_Pct"])
                dm_top3 = float(drow["DM_Top3_Rate_Pct"])
                dm_roi = float(drow["DM_Flat_Win_ROI_Pct"])
                dm_agree = (
                    float(drow["DM_Fav_Agree_Pct"])
                    if pd.notna(drow["DM_Fav_Agree_Pct"])
                    else None
                )
                dm_c_win = (
                    float(drow["DM_Contrarian_Win_Rate_Pct"])
                    if pd.notna(drow["DM_Contrarian_Win_Rate_Pct"])
                    else None
                )
                dm_c_roi = (
                    float(drow["DM_Contrarian_ROI_Pct"])
                    if pd.notna(drow["DM_Contrarian_ROI_Pct"])
                    else None
                )

                st.markdown(f"**JRA-VAN Data Mining #1 (`{dm_col} = 1`)**")
                d1, d2, d3, d4 = st.columns(4)
                d1.metric("Scored Flat Races", f"{dm_races:,}")
                d2.metric("Mining #1 Win Rate", f"{dm_win:.2f}%")
                d3.metric("Mining #1 Top-3 Rate", f"{dm_top3:.2f}%")
                d4.metric("Mining #1 Flat Win ROI", f"{dm_roi:.2f}%")

                reference_rows.append({
                    "Model_Name": f"★ JRA Data Mining #1 ({dm_col} = 1)",
                    "Architecture": "JRA-VAN Baseline",
                    "Eval_Dataset": "Fact_Results (Warehouse)",
                    "Evaluated_Races": dm_races,
                    "Top1_Win_Pct": dm_win,
                    "Top1_Top3_Pct": dm_top3,
                    "Top1_Flat_ROI_Pct": dm_roi,
                    "Fav_Agree_Pct": dm_agree,
                    "Contrarian_Win_Pct": dm_c_win,
                    "Contrarian_ROI_Pct": dm_c_roi,
                })
        except Exception as e:
            st.error(f"Could not fetch warehouse baselines: {e}")

    st.divider()

    # 2. Model-to-Model Comparison Table
    st.subheader("2. Model-to-Model Comparison")
    csv_path, eval_df = _load_evaluations_csv()

    if eval_df.empty:
        st.info(
            f"No evaluation records found yet at `{csv_path}`. Run evaluations in the **Analysis** tab first."
        )
        return

    if "Eval_Year" in eval_df.columns:
        eval_year_num = pd.to_numeric(eval_df["Eval_Year"], errors="coerce")
        filtered_df = eval_df[
            eval_year_num.between(int(start_year), int(end_year))
        ].copy()
    elif "eval_start_year" in eval_df.columns and "eval_end_year" in eval_df.columns:
        s_yr = pd.to_numeric(eval_df["eval_start_year"], errors="coerce")
        e_yr = pd.to_numeric(eval_df["eval_end_year"], errors="coerce")
        filtered_df = eval_df[
            (s_yr == int(start_year)) & (e_yr == int(end_year))
        ].copy()
    else:
        filtered_df = eval_df.copy()

    if filtered_df.empty:
        st.warning(
            f"No logged evaluations match `{start_year}–{end_year}` in `{csv_path}`. "
            "Adjust the year range above or run evaluations for those years in the **Analysis** tab."
        )
        return

    if "Logged_At_UTC" in filtered_df.columns:
        filtered_df = filtered_df.sort_values("Logged_At_UTC", ascending=False)

    if "Model_Name" in filtered_df.columns:
        filtered_df["Model_Name"] = filtered_df["Model_Name"].astype(str).str.strip()
        if dedupe_latest:
            filtered_df = filtered_df.drop_duplicates(subset=["Model_Name"], keep="first")
        # Sort ensembles first among logged models, then alphabetically by Model_Name
        is_ens = (
            filtered_df.get("Architecture", pd.Series("", index=filtered_df.index))
            .astype(str)
            .str.lower()
            .eq("ensemble")
        )
        filtered_df = (
            filtered_df.assign(_is_ens=is_ens)
            .sort_values(["_is_ens", "Model_Name"], ascending=[False, True])
            .drop(columns=["_is_ens"])
            .reset_index(drop=True)
        )
    else:
        filtered_df = filtered_df.reset_index(drop=True)

    total_logged_models = len(filtered_df)
    filtered_df = _render_model_filters(filtered_df, total_logged_models)

    if filtered_df.empty:
        st.info("No logged models match the current filter criteria.")
        return

    # Pin both warehouse reference rows at the top of the comparison table
    if reference_rows:
        filtered_df = pd.concat(
            [pd.DataFrame(reference_rows), filtered_df], ignore_index=True
        )

    id_cols = [
        c
        for c in [
            "Model_Name",
            "Architecture",
            "Num_Features",
            "Eval_Dataset",
            "Evaluated_Races",
            "Logged_At_UTC",
        ]
        if c in filtered_df.columns
    ]
    available_metric_cols = [
        c for c in METRIC_DISPLAY_NAMES if c in filtered_df.columns
    ]

    display_df = filtered_df[id_cols + available_metric_cols].rename(
        columns={
            "Model_Name": "Model",
            "Architecture": "Architecture",
            "Num_Features": "Features",
            "Eval_Dataset": "Evaluation Dataset",
            "Evaluated_Races": "Races",
            "Logged_At_UTC": "Evaluated At",
            **METRIC_DISPLAY_NAMES,
        }
    )

    highlight_cols = [METRIC_DISPLAY_NAMES[c] for c in available_metric_cols]

    for int_col in ("Races", "Features"):
        if int_col in display_df.columns:
            display_df[int_col] = pd.to_numeric(display_df[int_col], errors="coerce")
    for disp_col in highlight_cols:
        display_df[disp_col] = pd.to_numeric(display_df[disp_col], errors="coerce")

    fmt_map: dict[str, Any] = {
        "Races": lambda x: f"{int(round(float(x))):,}" if pd.notna(x) else "N/A",
        "Features": lambda x: f"{int(round(float(x)))}" if pd.notna(x) else "—",
        "Architecture": lambda x: str(x) if pd.notna(x) and str(x).strip() else "—",
        "Evaluated At": lambda x: str(x) if pd.notna(x) and str(x).strip() else "—",
    }
    for raw_col, disp_col in METRIC_DISPLAY_NAMES.items():
        if disp_col not in display_df.columns:
            continue
        if raw_col in FIVE_DECIMAL_COLS:
            fmt_map[disp_col] = lambda x: f"{float(x):.5f}" if pd.notna(x) else "N/A"
        elif raw_col in FOUR_DECIMAL_COLS:
            fmt_map[disp_col] = lambda x: f"{float(x):.4f}" if pd.notna(x) else "N/A"
        else:
            fmt_map[disp_col] = lambda x: f"{float(x):.2f}%" if pd.notna(x) else "N/A"

    styled_df = _highlight_columns(
        display_df,
        numeric_cols=highlight_cols,
        use_best_direction=best_direction_highlight,
    ).format(fmt_map)

    st.dataframe(
        styled_df,
        use_container_width=True,
        hide_index=True,
    )

    if st.button("Refresh Summary Data", key="summary_refresh_btn"):
        _resolve_dm_rank_column.clear()
        _fetch_jra_favorite_baseline.clear()
        _fetch_jra_datamining_baseline.clear()
        st.rerun()
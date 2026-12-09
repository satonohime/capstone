import glob
import json
import os
import sys
import traceback
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
import pandas as pd
from sqlalchemy import text
import streamlit as st
from utils.streamlit.code_mapper import (
    get_column_display_labels,
    load_code_mappings,
    translate_dataframe,
)

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, ".."))
for _p in (_CURRENT_DIR, _PROJECT_ROOT, os.getenv("ML_TRAINING_DIR")):
    if _p and os.path.exists(os.path.join(_p, "training_utils.py")):
        if _p not in sys.path:
            sys.path.insert(0, _p)
        break

try:
    from ml_training.training_utils import (
        add_normalized_market_features,
        race_normalize_scores,
    )
except ModuleNotFoundError:
    from training_utils import (
        add_normalized_market_features,
        race_normalize_scores,
    )

MARKET_FEATURES = {
    "Odds",
    "Ninki",
    "DM_Time_Seconds",
    "DM_Jyuni",
    "Market_Implied_Prob",
    "Market_Prob_vs_Uniform",
    "Ninki_Pct",
    "Log_Odds_Ratio_To_Fav",
    "Log_Odds_Step_From_Prev_Rank",
    "Race_Market_HHI",
}
PEDIGREE_FEATURES = {
    "Sire_3Y_Starts",
    "Sire_3Y_Win_Rate",
    "Sire_3Y_Top3_Rate",
    "Sire_Surface_Top3_Rate",
    "Sire_DistCat_Top3_Rate",
    "BMS_3Y_Top3_Rate",
    "BMS_Surface_Top3_Rate",
    "Dam_Own_Career_Starts",
    "Dam_Own_Win_Rate",
}

JYO_OPTIONS = {
    "01": "01 - Sapporo (札幌)",
    "02": "02 - Hakodate (函館)",
    "03": "03 - Fukushima (福島)",
    "04": "04 - Niigata (新潟)",
    "05": "05 - Tokyo (東京)",
    "06": "06 - Nakayama (中山)",
    "07": "07 - Chukyo (中京)",
    "08": "08 - Kyoto (京都)",
    "09": "09 - Hanshin (阪神)",
    "10": "10 - Kokura (小倉)",
}


def _report_issue(
    friendly_message: str,
    exc: Optional[BaseException] = None,
    show_details: bool = False,
    level: str = "warning",
) -> None:
    if level == "info":
        st.info(friendly_message)
    else:
        st.warning(friendly_message)

    if show_details and exc is not None:
        detail_text = "".join(
            traceback.format_exception(type(exc), exc, exc.__traceback__)
        ).strip()
        with st.expander("Detailed Error Information", expanded=True):
            st.code(detail_text, language="text")


def get_training_dir() -> str:
    return os.getenv("ML_TRAINING_DIR", "./ml_training")


def _get_model_and_sidecar_dirs() -> Tuple[str, List[str]]:
    training_dir = get_training_dir()
    models_dir = os.getenv(
        "MODEL_EXPORT_PATH", os.path.join(training_dir, "models")
    )
    sidecar_candidates = [
        os.getenv("SIDECAR_DIR"),
        os.path.join(training_dir, "sidecars"),
        models_dir,
        training_dir,
    ]
    sidecar_dirs = [
        d for d in dict.fromkeys(sidecar_candidates) if d and os.path.isdir(d)
    ]
    return models_dir, sidecar_dirs


def _find_sidecar_path(model_name: str, sidecar_dirs: List[str]) -> Optional[str]:
    for d in sidecar_dirs:
        for suffix in (".meta.json", ".json"):
            candidate = os.path.join(d, f"{model_name}{suffix}")
            if os.path.exists(candidate):
                return candidate
    return None


def _find_onnx_path(
    model_name: str, models_dir: str, training_dir: str
) -> Optional[str]:
    for d in (
        models_dir,
        os.path.join(training_dir, "models"),
        training_dir,
    ):
        if d:
            candidate = os.path.join(d, f"{model_name}.onnx")
            if os.path.exists(candidate):
                return candidate
    return None


def get_available_models() -> List[str]:
    training_dir = get_training_dir()
    models_dir, sidecar_dirs = _get_model_and_sidecar_dirs()
    names = set()

    if os.path.isdir(models_dir):
        for f in os.listdir(models_dir):
            if f.endswith(".onnx"):
                names.add(f[: -len(".onnx")])

    for d in sidecar_dirs:
        for sc_path in glob.glob(os.path.join(d, "*.meta.json")) + glob.glob(
            os.path.join(d, "*.json")
        ):
            fname = os.path.basename(sc_path)
            m_name = (
                fname[: -len(".meta.json")]
                if fname.endswith(".meta.json")
                else os.path.splitext(fname)[0]
            )
            if _find_onnx_path(m_name, models_dir, training_dir):
                names.add(m_name)
                continue
            try:
                with open(sc_path, "r", encoding="utf-8-sig") as f:
                    meta = json.load(f)
                if meta.get("model_type") == "ensemble" or "base_models" in meta:
                    names.add(m_name)
            except Exception:
                continue

    return sorted(names)


@st.cache_resource
def load_model_session(
    model_name: str, _visited: Tuple[str, ...] = ()
) -> Tuple[Optional[ort.InferenceSession], List[str], Dict[str, Any]]:
    if model_name in _visited:
        raise RuntimeError(f"Circular ensemble reference detected for '{model_name}'.")
    next_visited = _visited + (model_name,)

    training_dir = get_training_dir()
    models_dir, sidecar_dirs = _get_model_and_sidecar_dirs()
    sidecar_path = _find_sidecar_path(model_name, sidecar_dirs)

    if not sidecar_path:
        raise FileNotFoundError(
            f"Sidecar metadata for '{model_name}' was not found."
        )

    with open(sidecar_path, "r", encoding="utf-8-sig") as f:
        sidecar = json.load(f)

    if sidecar.get("model_type") == "ensemble" or "base_models" in sidecar:
        base_models = sidecar.get("base_models", [])
        feature_cols = list(
            sidecar.get("features") or sidecar.get("feature_columns") or []
        )
        if not feature_cols:
            for b_name in base_models:
                _, b_feats, _ = load_model_session(b_name, next_visited)
                for col in b_feats:
                    if col not in feature_cols:
                        feature_cols.append(col)
        model_meta = {
            "is_ensemble": True,
            "base_models": base_models,
            "temperatures": sidecar.get("temperatures", {}),
            "weights": sidecar.get("weights", {}),
            "market_beta": float(sidecar.get("market_beta", 0.0)),
            "numeric_features": feature_cols,
            "categorical_features": [],
        }
        return None, feature_cols, model_meta

    onnx_path = _find_onnx_path(model_name, models_dir, training_dir)
    if not onnx_path:
        raise FileNotFoundError(
            f"ONNX artifact for '{model_name}' was not found."
        )

    feature_cols = list(
        sidecar.get("features") or sidecar.get("feature_columns") or []
    )
    if not feature_cols:
        raise ValueError(
            f"No feature columns defined in sidecar for '{model_name}'."
        )

    categorical_features = sidecar.get("categorical_features", [])
    numeric_features = sidecar.get(
        "numeric_features",
        [c for c in feature_cols if c not in set(categorical_features)],
    )
    as_single_tensor = sidecar.get("as_single_tensor")

    session = ort.InferenceSession(
        onnx_path, providers=["CPUExecutionProvider"]
    )
    model_meta = {
        "is_ensemble": False,
        "as_single_tensor": as_single_tensor,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
    }
    return session, feature_cols, model_meta


def select_feature_procedure(feature_cols: List[str]) -> str:
    """Picks the optimal warehouse stored procedure required by the model's feature set."""
    feature_set = set(feature_cols)
    uses_market = bool(feature_set & MARKET_FEATURES)
    uses_pedigree = bool(feature_set & PEDIGREE_FEATURES)

    if uses_market and uses_pedigree:
        return "[dbo].[sp_Get_Race_PreRace_Features_Pedigree]"
    if uses_market:
        return "[dbo].[sp_Get_Race_PreRace_Features]"
    if uses_pedigree:
        return "[dbo].[sp_Get_Race_PreRace_Features_NoMarket_Pedigree]"
    return "[dbo].[sp_Get_Race_PreRace_Features_NoMarket]"


@st.cache_data
def query_race_summary(_db, target_race: Dict[str, Any]) -> pd.DataFrame:
    """Fetches Race_SK and environmental context from the warehouse."""
    if _db is None:
        raise RuntimeError("Database connection is not initialized.")
    query = text("""
        SELECT
            r.Race_SK,
            r.Year,
            r.MonthDay,
            r.RaceDate,
            r.JyoCD,
            r.RaceNum,
            r.Kyori AS Distance,
            r.TrackCD,
            r.CourseKubunCD,
            r.TenkoCD,
            r.SibaBabaCD,
            r.DirtBabaCD,
            r.SyussoTosu,
            COALESCE(NULLIF(r.Hondai, N''), r.Ryakusyo10, N'一般競走') AS race_name
        FROM [dbo].[Dim_Race] r
        WHERE r.Year = :year
          AND r.JyoCD = :jyo
          AND r.MonthDay = :monthday
          AND TRY_CAST(r.RaceNum AS INT) = :racenum;
    """)
    return pd.read_sql(query, _db, params=target_race)


@st.cache_data
def query_race_features(_db, race_sk: int, proc_name: str) -> pd.DataFrame:
    """Executes the target warehouse feature extraction stored procedure by Race_SK."""
    if _db is None:
        raise RuntimeError("Database connection is not initialized.")
    query = text(f"""
        EXEC {proc_name}
            @Target_Race_SK = :race_sk;
    """)
    return pd.read_sql(query, _db, params={"race_sk": int(race_sk)})


def _prepare_features_df(
    df: pd.DataFrame, feature_cols: List[str]
) -> pd.DataFrame:
    prepared = df.copy()
    if "Race_SK" not in prepared.columns and len(prepared) > 0:
        prepared["Race_SK"] = 0
    if "Gate_No" not in prepared.columns and len(prepared) > 0:
        prepared["Gate_No"] = np.arange(1, len(prepared) + 1)

    norm_cols = {
        "Market_Implied_Prob",
        "Market_Prob_vs_Uniform",
        "Ninki_Pct",
        "Log_Odds_Ratio_To_Fav",
        "Log_Odds_Step_From_Prev_Rank",
        "Race_Market_HHI",
    }
    if set(feature_cols) & norm_cols and "Odds" in prepared.columns:
        prepared = add_normalized_market_features(prepared)

    return prepared


def run_prediction(
    df: pd.DataFrame,
    session: Optional[ort.InferenceSession],
    feature_cols: List[str],
    model_meta: Dict[str, Any],
) -> pd.DataFrame:
    if df.empty:
        return df

    prepared_df = _prepare_features_df(df, feature_cols)

    if model_meta.get("is_ensemble"):
        base_models: List[str] = model_meta.get("base_models", [])
        temperatures: Dict[str, float] = model_meta.get("temperatures", {})
        weights: Dict[str, float] = model_meta.get("weights", {})
        market_beta: float = float(model_meta.get("market_beta", 0.0))

        combined_logits = np.zeros(len(prepared_df), dtype=np.float64)
        used_any = False

        for b_name in base_models:
            w = float(weights.get(b_name, 0.0))
            if w <= 0.0:
                continue
            b_sess, b_feats, b_meta = load_model_session(b_name)
            b_pred = run_prediction(prepared_df, b_sess, b_feats, b_meta)
            b_scores = pd.to_numeric(
                b_pred["prediction_score"], errors="coerce"
            ).to_numpy(dtype=np.float64)
            b_probs = race_normalize_scores(
                prepared_df, b_scores, is_logit=False
            ).astype(np.float64)
            temp = max(float(temperatures.get(b_name, 1.0)), 1e-3)
            cal_p = race_normalize_scores(
                prepared_df,
                np.log(np.clip(b_probs, 1e-7, 1.0)) / temp,
                is_logit=True,
            ).astype(np.float64)
            combined_logits += w * np.log(np.clip(cal_p, 1e-7, 1.0))
            used_any = True

        if not used_any:
            raise ValueError("Ensemble has no active base models with positive weight.")

        if market_beta > 0.0 and "Odds" in prepared_df.columns:
            valid_odds = pd.to_numeric(prepared_df["Odds"], errors="coerce")
            valid_odds = valid_odds.where(valid_odds >= 1.0)
            raw_imp = 1.0 / valid_odds
            mkt_p = (
                raw_imp / raw_imp.groupby(prepared_df["Race_SK"]).transform("sum")
            ).to_numpy(dtype=np.float64)
            valid_mask = np.isfinite(mkt_p) & (mkt_p > 0.0)
            if valid_mask.any():
                safe_mkt = np.where(valid_mask, np.clip(mkt_p, 1e-7, 1.0), 1.0)
                combined_logits = np.where(
                    valid_mask,
                    combined_logits + market_beta * np.log(safe_mkt),
                    combined_logits,
                )

        ens_probs = race_normalize_scores(
            prepared_df, combined_logits, is_logit=True
        )
        df_pred = prepared_df.copy()
        df_pred["prediction_score"] = ens_probs
        df_pred["predicted_rank"] = (
            df_pred["prediction_score"]
            .rank(ascending=False, method="min")
            .astype(int)
        )
        return df_pred.sort_values(by="predicted_rank", ascending=True)

    missing = [col for col in feature_cols if col not in prepared_df.columns]
    if missing:
        raise KeyError(f"Missing required model features: {missing}")

    assert session is not None
    input_names = [meta.name for meta in session.get_inputs()]
    categorical_set = set(model_meta.get("categorical_features", []))
    numeric_set = set(model_meta.get("numeric_features", []))
    as_single_tensor = model_meta.get("as_single_tensor")

    if as_single_tensor is None:
        as_single_tensor = (
            len(input_names) == 1 and input_names[0] not in feature_cols
        )

    feature_df = prepared_df[feature_cols].copy()
    for col in feature_cols:
        if col in numeric_set or col not in categorical_set:
            feature_df[col] = pd.to_numeric(feature_df[col], errors="coerce")

    if as_single_tensor:
        tensor_name = input_names[0]
        matrix = feature_df[feature_cols].to_numpy(dtype="float32")
        matrix = np.nan_to_num(matrix, nan=0.0)
        inputs = {tensor_name: matrix}
    else:
        inputs = {}
        for col in feature_cols:
            if col in categorical_set:
                inputs[col] = (
                    feature_df[col]
                    .fillna("")
                    .astype(str)
                    .to_numpy(dtype=str)
                    .reshape(-1, 1)
                )
            else:
                values = feature_df[col].to_numpy(dtype="float32").reshape(-1, 1)
                inputs[col] = np.nan_to_num(values, nan=0.0)

    outputs = session.run(None, inputs)

    if len(outputs) > 1:
        probabilities_output = outputs[1]
        if isinstance(probabilities_output, list) and isinstance(
            probabilities_output[0], dict
        ):
            y_proba = [p.get(1, 0.0) for p in probabilities_output]
        elif (
            hasattr(probabilities_output, "shape")
            and len(probabilities_output.shape) == 2
        ):
            y_proba = probabilities_output[:, 1]
        else:
            y_proba = np.array(probabilities_output).flatten()
    else:
        y_proba = np.array(outputs[0]).flatten()

    df_pred = prepared_df.copy()
    df_pred["prediction_score"] = y_proba
    df_pred["predicted_rank"] = (
        df_pred["prediction_score"].rank(ascending=False, method="min").astype(int)
    )
    return df_pred.sort_values(by="predicted_rank", ascending=True)


def render(db):
    hdr_col, toggle_col = st.columns([4.5, 1.5])
    with hdr_col:
        st.header("Race Prediction")
    with toggle_col:
        st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)
        show_error_details = st.checkbox(
            "Show error details",
            value=False,
            key="pred_show_error_details",
            help="Reveal technical error details and tracebacks when an issue occurs.",
        )

    available_models = get_available_models()
    if not available_models:
        st.info(
            "No trained models are available yet. Train a model in the **Training** tab first."
        )
        return

    st.subheader("1. Select Model")
    selected_model = st.selectbox("Select Model", available_models)

    try:
        session, feature_cols, model_meta = load_model_session(selected_model)
    except Exception as exc:
        _report_issue(
            f"Unable to load **{selected_model}**. Check its model files or retrain it.",
            exc=exc,
            show_details=show_error_details,
        )
        return

    proc_name = select_feature_procedure(feature_cols)

    # Step 2: Select Race
    st.subheader("2. Select Race")
    try:
        code_mappings = load_code_mappings(db) or {}
    except Exception as exc:
        code_mappings = {}
        _report_issue(
            "Racecourse reference labels could not be loaded; using default course names.",
            exc=exc,
            show_details=show_error_details,
            level="info",
        )

    jyo_ref = code_mappings.get("2001", {})
    jyo_choices = (
        {k: f"{k} - {v}" for k, v in sorted(jyo_ref.items()) if k in JYO_OPTIONS}
        if jyo_ref
        else JYO_OPTIONS
    )

    col_year, col_month, col_day, col_jyo, col_num, col_btn = st.columns(
        [1, 0.9, 0.9, 1.5, 0.9, 1.2]
    )

    with col_year:
        year = st.number_input("Year", value=2026, step=1)
    with col_month:
        month = st.selectbox(
            "Month",
            options=list(range(1, 13)),
            format_func=lambda x: f"{x:02d}",
            index=4,
        )
    with col_day:
        day = st.selectbox(
            "Day",
            options=list(range(1, 32)),
            format_func=lambda x: f"{x:02d}",
            index=9,
        )
    with col_jyo:
        jyo_keys = list(jyo_choices.keys())
        default_jyo_idx = jyo_keys.index("05") if "05" in jyo_keys else 0
        jyo = st.selectbox(
            "Racecourse (JyoCD)",
            options=jyo_keys,
            format_func=lambda k: jyo_choices[k],
            index=default_jyo_idx,
        )
    with col_num:
        racenum = st.number_input(
            "RaceNum", min_value=1, max_value=12, value=11, step=1
        )

    monthday = f"{month:02d}{day:02d}"
    target_race = {
        "year": str(year),
        "jyo": str(jyo).zfill(2),
        "monthday": str(monthday),
        "racenum": int(racenum),
    }

    with col_btn:
        st.markdown("<br>", unsafe_allow_html=True)
        search_clicked = st.button("Search Race", type="primary")

    if search_clicked:
        for key in ("verified_race", "race_info", "df_race"):
            st.session_state.pop(key, None)

        with st.spinner("Searching for race..."):
            try:
                summary_df = query_race_summary(db, target_race)
                if summary_df.empty:
                    st.info(
                        f"No race found for {year}-{month:02d}-{day:02d} "
                        f"({target_race['jyo']} R{racenum})."
                    )
                else:
                    st.session_state["verified_race"] = target_race
                    st.session_state["race_info"] = summary_df
                    st.success(f"Race found for {monthday}.")
            except Exception as exc:
                _report_issue(
                    "Unable to search for the selected race right now.",
                    exc=exc,
                    show_details=show_error_details,
                )

    # Display Race Summary Card
    if "verified_race" in st.session_state and "race_info" in st.session_state:
        race_info = st.session_state["race_info"]
        if not race_info.empty:
            raw_info = race_info.iloc[0].to_dict()
            race_sk = int(raw_info["Race_SK"])

            try:
                df_info_translated = translate_dataframe(race_info, db)
                trans_info = df_info_translated.iloc[0].to_dict()
            except Exception as exc:
                trans_info = raw_info
                _report_issue(
                    "Showing raw race codes because reference translation was unavailable.",
                    exc=exc,
                    show_details=show_error_details,
                    level="info",
                )

            st.markdown("---")
            st.subheader("Race Overview")
            r_col1, r_col2, r_col3, r_col4, r_col5, r_col6 = st.columns(6)

            with r_col1:
                st.caption("Race Name")
                st.write(trans_info.get("race_name") or "Standard Race")
            with r_col2:
                st.caption("Racecourse")
                st.write(trans_info.get("JyoCD") or "N/A")
            with r_col3:
                st.caption("Track Type")
                st.write(trans_info.get("TrackCD") or "N/A")
            with r_col4:
                kyori = trans_info.get("Distance")
                st.caption("Distance")
                st.write(f"{int(kyori)}m" if pd.notna(kyori) and kyori else "N/A")
            with r_col5:
                raw_track = str(raw_info.get("TrackCD") or "").strip()
                raw_siba = raw_info.get("SibaBabaCD")
                if raw_track.startswith("2") and raw_track >= "23":
                    baba = trans_info.get("DirtBabaCD") or "N/A"
                elif pd.notna(raw_siba) and str(raw_siba).strip() not in ("", "0"):
                    baba = trans_info.get("SibaBabaCD") or "N/A"
                else:
                    baba = trans_info.get("DirtBabaCD") or "N/A"
                st.caption("Track Condition")
                st.write(baba)
            with r_col6:
                st.caption("Weather")
                st.write(trans_info.get("TenkoCD") or "N/A")

            if st.button("Load Race Features & Card", type="secondary"):
                with st.spinner("Loading pre-race features..."):
                    try:
                        df_race = query_race_features(db, race_sk, proc_name)
                        if df_race.empty:
                            st.info(
                                "No pre-race features are available for this race yet."
                            )
                        else:
                            df_race.insert(0, "Include", True)
                            st.session_state["df_race"] = df_race
                            st.success(f"Loaded {len(df_race)} runners.")
                    except Exception as exc:
                        _report_issue(
                            "Unable to load pre-race features for this race.",
                            exc=exc,
                            show_details=show_error_details,
                        )

    # Step 3: Participant Selection & Inference Block
    if "df_race" in st.session_state and not st.session_state["df_race"].empty:
        st.markdown("---")
        st.subheader("3. Participant Selection")
        st.caption("Uncheck participants you want to exclude from prediction:")

        raw_df_race = st.session_state["df_race"]
        try:
            display_editor_df = translate_dataframe(raw_df_race, db)
        except Exception as exc:
            display_editor_df = raw_df_race.copy()
            _report_issue(
                "Showing unmapped runner fields because code translation was unavailable.",
                exc=exc,
                show_details=show_error_details,
                level="info",
            )

        if "Include" not in display_editor_df.columns:
            display_editor_df.insert(0, "Include", True)

        display_labels = get_column_display_labels()

        editor_display_candidates = [
            "Include",
            "Gate_No",
            "Bracket_No",
            "Horse_Name",
            "Jockey_Name",
            "Trainer_Name",
            "Assigned_Weight_kg",
            "Body_Weight_kg",
            "Body_Weight_Delta_kg",
            "Odds",
            "Ninki",
            "Days_Since_Last_Race",
            "Dominant_Running_Style",
        ]
        editor_columns = [
            c for c in editor_display_candidates if c in display_editor_df.columns
        ]

        editor_subset_df = display_editor_df[editor_columns]

        editor_column_config = {
            col: st.column_config.Column(
                label=display_labels.get(col, col.replace("_", " ").title()),
                disabled=True,
            )
            for col in editor_subset_df.columns
            if col != "Include"
        }
        editor_column_config["Include"] = st.column_config.CheckboxColumn(
            "Include", help="Select to include in prediction", default=True
        )

        edited_df = st.data_editor(
            editor_subset_df,
            column_config=editor_column_config,
            use_container_width=True,
            key="participant_editor",
        )

        if st.button("Generate Predictions", type="primary"):
            included_gates = edited_df[edited_df["Include"] == True][
                "Gate_No"
            ].tolist()

            if not included_gates:
                st.info(
                    "Select at least one participant to generate predictions."
                )
            else:
                filtered_df = raw_df_race[
                    raw_df_race["Gate_No"].isin(included_gates)
                ].copy()

                with st.spinner("Generating predictions..."):
                    try:
                        results_df = run_prediction(
                            filtered_df, session, feature_cols, model_meta
                        )
                        if results_df.empty:
                            st.info(
                                "No prediction rows were returned for the selected runners."
                            )
                            return

                        st.success("Predictions generated.")

                        try:
                            translated_results_df = translate_dataframe(
                                results_df, db
                            )
                        except Exception as exc:
                            translated_results_df = results_df.copy()
                            _report_issue(
                                "Showing raw result codes because code translation was unavailable.",
                                exc=exc,
                                show_details=show_error_details,
                                level="info",
                            )

                        result_display_cols = [
                            "predicted_rank",
                            "Gate_No",
                            "Horse_Name",
                            "Jockey_Name",
                            "prediction_score",
                            "Odds",
                            "Ninki",
                            "Days_Since_Last_Race",
                            "Dominant_Running_Style",
                        ]
                        final_view_cols = [
                            c
                            for c in result_display_cols
                            if c in translated_results_df.columns
                        ]
                        final_view = translated_results_df[
                            final_view_cols
                        ].reset_index(drop=True)

                        final_column_config = {
                            col: (
                                st.column_config.NumberColumn(
                                    label=display_labels.get(
                                        col, col.replace("_", " ").title()
                                    ),
                                    format="%.4f",
                                )
                                if col == "prediction_score"
                                else st.column_config.Column(
                                    label=display_labels.get(
                                        col, col.replace("_", " ").title()
                                    )
                                )
                            )
                            for col in final_view.columns
                        }

                        st.dataframe(
                            final_view,
                            column_config=final_column_config,
                            use_container_width=True,
                            hide_index=True,
                        )
                    except Exception as exc:
                        _report_issue(
                            f"Predictions could not be generated with **{selected_model}**.",
                            exc=exc,
                            show_details=show_error_details,
                        )
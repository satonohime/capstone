import os
import pandas as pd
from sqlalchemy import create_engine, text
import streamlit as st

# Maps DataFrame columns to exact [dbo].[Ref_Code].[Code_Category] values
COLUMN_TO_CODE_CATEGORY = {
    "JyoCD": "JyoCD",
    "YoubiCD": "YoubiCD",
    "GradeCD": "GradeCD",
    "SyubetuCD": "SyubetuCD",
    "KigoCD": "KigoCD",
    "JyokenCD": "JyokenCD",
    "JyokenCD1": "JyokenCD",
    "JyokenCD2": "JyokenCD",
    "JyokenCD3": "JyokenCD",
    "JyokenCD4": "JyokenCD",
    "JyokenCD5": "JyokenCD",
    "JyuryoCD": "JyuryoCD",
    "TrackCD": "TrackCD",
    "BabaCD": "BabaCD",
    "SibaBabaCD": "BabaCD",
    "DirtBabaCD": "BabaCD",
    "TenkoCD": "TenkoCD",
    "IJyoCD": "IJyoCD",
    "FinishStatusCD": "IJyoCD",
    "HinsyuCD": "HinsyuCD",
    "SexCD": "SexCD",
    "KeiroCD": "KeiroCD",
    "TozaiCD": "TozaiCD",
    "SikakuCD": "SikakuCD",
    "MinaraiCD": "MinaraiCD",
    "HumanSex": "HumanSex",
    "KyakusituKubun": "KyakusituKubun",
    "Dominant_Running_Style": "KyakusituKubun",
}

# Fallback labels for values not in Ref_Code (e.g., '0' debut running style)
FALLBACK_CODE_LABELS = {
    "Dominant_Running_Style": {
        "0": "Unknown / Debut (不明)",
    },
    "KyakusituKubun": {
        "0": "Unset (未設定)",
    },
}

# Presentation layer headers for Streamlit tables and editors
UI_COLUMN_LABELS = {
    "Include": "Include",
    "predicted_rank": "Pred. Rank",
    "prediction_score": "Win Prob / Score",
    "Race_SK": "Race ID",
    "Race_Year": "Year",
    "Gate_No": "Gate #",
    "Bracket_No": "Bracket",
    "Umaban": "Gate #",
    "Wakuban": "Bracket",
    "Horse_Name": "Horse",
    "Jockey_Name": "Jockey",
    "Trainer_Name": "Trainer",
    "JyoCD": "Racecourse",
    "TrackCD": "Track",
    "Distance": "Distance (m)",
    "Kyori": "Distance (m)",
    "CourseKubunCD": "Course",
    "TenkoCD": "Weather",
    "SibaBabaCD": "Turf Going",
    "DirtBabaCD": "Dirt Going",
    "GradeCD": "Grade",
    "Assigned_Weight_kg": "Weight (kg)",
    "Body_Weight_kg": "Body Wt (kg)",
    "Body_Weight_Delta_kg": "Wt Delta (kg)",
    "Weight_Burden_Ratio": "Burden Ratio",
    "Days_Since_Last_Race": "Days Rest",
    "Career_Starts": "Starts",
    "Career_Win_Rate": "Win %",
    "Career_Top3_Rate": "Top-3 %",
    "L3_Avg_Rank": "L3 Avg Rank",
    "L3_Avg_Margin_Sec": "L3 Margin (s)",
    "L3_Avg_Last3F": "L3 Closing 3F",
    "L3_Avg_First_Corner_Pos_Pct": "L3 1st Corner %",
    "Surface_Win_Rate": "Surface Win %",
    "Surface_Top3_Rate": "Surface Top-3 %",
    "Distance_Win_Rate": "Dist. Win %",
    "Dominant_Running_Style": "Running Style",
    "Hist_Nige_Rate": "Front-Runner %",
    "Hist_Senko_Rate": "Stalker %",
    "Hist_Sashi_Rate": "Closer %",
    "Hist_Oikomi_Rate": "Deep Closer %",
    "Is_Jockey_Switch": "Jockey Switch",
    "Jockey_90D_Win_Rate": "Jockey 90D Win %",
    "Jockey_90D_Top3_Rate": "Jockey 90D Top-3 %",
    "Sire_3Y_Starts": "Sire 3Y Starts",
    "Sire_3Y_Win_Rate": "Sire 3Y Win %",
    "Sire_3Y_Top3_Rate": "Sire 3Y Top-3 %",
    "Sire_Surface_Top3_Rate": "Sire Surface Top-3 %",
    "Sire_DistCat_Top3_Rate": "Sire Dist. Top-3 %",
    "BMS_3Y_Top3_Rate": "BMS 3Y Top-3 %",
    "BMS_Surface_Top3_Rate": "BMS Surface Top-3 %",
    "Dam_Own_Career_Starts": "Dam Starts",
    "Dam_Own_Win_Rate": "Dam Win %",
    "Odds": "Win Odds",
    "Ninki": "Popularity",
    "DM_Time_Seconds": "DM Pred. Time (s)",
    "DM_Jyuni": "DM Pred. Rank",
    "Target_Finish_Rank": "Actual Rank",
    "Target_Finish_Time_Sec": "Finish Time (s)",
    "Label_Win": "Won",
    "Label_Top3": "Placed (Top 3)",
}


@st.cache_resource
def _get_default_warehouse_engine():
  """Builds a fallback SQLAlchemy engine for EDBWarehouse if _db is not passed."""
  conn_str = os.getenv("WAREHOUSE_DB_URL") or os.getenv("DATABASE_URL")
  if conn_str:
    return create_engine(conn_str)

  host = os.getenv("HOST", "localhost")
  driver = os.getenv("ODBC_DRIVER", "ODBC Driver 17 for SQL Server").replace(
      " ", "+"
  )
  return create_engine(
      f"mssql+pyodbc://@{host}/EDBWarehouse?driver={driver}&trusted_connection=yes"
  )


@st.cache_data(ttl=3600, show_spinner=False)
def _query_ref_code_table(_db) -> dict[str, dict[str, str]]:
  """Loads Code_Category -> Code_Value -> 'Name_EN (Name_JP)' from [dbo].[Ref_Code]."""
  engine = _db if _db is not None else _get_default_warehouse_engine()
  query = text("""
        SELECT
            Code_Category,
            Code_Value,
            Name_JP,
            Name_EN
        FROM [EDBWarehouse].[dbo].[Ref_Code]
        ORDER BY Code_Category, Sort_Order, Code_Value;
    """)
  ref_df = pd.read_sql(query, engine)

  mappings: dict[str, dict[str, str]] = {}
  for row in ref_df.itertuples(index=False):
    category = str(row.Code_Category).strip()
    code_val = str(row.Code_Value).strip()
    en_val = str(row.Name_EN or "").strip()
    jp_val = str(row.Name_JP or "").strip()

    if en_val and jp_val and en_val != jp_val:
      display_val = f"{en_val} ({jp_val})"
    else:
      display_val = en_val or jp_val or code_val

    mappings.setdefault(category, {})[code_val] = display_val

  return mappings


def load_code_mappings(_db=None) -> dict[str, dict[str, str]]:
  """Returns cached code mappings keyed by Code_Category from [dbo].[Ref_Code]."""
  mappings = _query_ref_code_table(_db)
  if not mappings:
    _query_ref_code_table.clear()
  return mappings


def translate_dataframe(df: pd.DataFrame, _db=None) -> pd.DataFrame:
  """Translates raw JRA-VAN codes in a DataFrame using [dbo].[Ref_Code]."""
  if df is None or df.empty:
    return df

  df_translated = df.copy()
  warehouse_mappings = load_code_mappings(_db)

  for col in df_translated.columns:
    code_category = COLUMN_TO_CODE_CATEGORY.get(col)
    if not code_category:
      continue

    lookup = dict(warehouse_mappings.get(code_category, {}))
    if col in FALLBACK_CODE_LABELS:
      for k, v in FALLBACK_CODE_LABELS[col].items():
        lookup.setdefault(k, v)

    if not lookup:
      continue

    def map_code(val, _lookup=lookup):
      if pd.isna(val) or val is None:
        return val
      key = str(val).strip()
      if key in _lookup:
        return _lookup[key]
      if key.isdigit() and key.zfill(2) in _lookup:
        return _lookup[key.zfill(2)]
      return val

    df_translated[col] = df_translated[col].apply(map_code)

  return df_translated


def get_column_display_labels() -> dict[str, str]:
  """Returns human-readable presentation headers for all warehouse & feature columns."""
  return dict(UI_COLUMN_LABELS)
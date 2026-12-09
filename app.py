import os
import sys

from dotenv import load_dotenv
from sqlalchemy import create_engine
import streamlit as st

load_dotenv()

_ML_TRAINING_DIR = os.getenv("ML_TRAINING_DIR")
if (
    _ML_TRAINING_DIR
    and os.path.isdir(_ML_TRAINING_DIR)
    and _ML_TRAINING_DIR not in sys.path
):
  sys.path.insert(0, _ML_TRAINING_DIR)

from modules.analysis import analysis_section_view, summary_view
from modules.predictions import pred_section_view
from modules.training import parquet_dataset_view, training_section_view

env_driver = os.getenv("DRIVER")
env_host = os.getenv("HOST")
env_database = os.getenv("DATABASE")
env_warehouse = os.getenv("WAREHOUSE_DB")


@st.cache_resource
def connect_db(db_name: str):
  if not all([env_driver, env_host, db_name]):
    return None
  params = (
      f"DRIVER={{{env_driver}}};SERVER={env_host};"
      f"DATABASE={db_name};Trusted_Connection=yes"
  )
  return create_engine(
      f"mssql+pyodbc:///?odbc_connect={params}",
      pool_pre_ping=True,
      fast_executemany=True,
  )


db = connect_db(env_database)
warehouse_db = connect_db(env_warehouse)

st.set_page_config(page_title="JRA Racing ML Dashboard", layout="wide")
st.title("Dashboard")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Datasets",
    "Training",
    "Predictions",
    "Analysis",
    "Summary",
])

with tab1:
  parquet_dataset_view.render(db)
with tab2:
  training_section_view.render(db)
with tab3:
  pred_section_view.render(warehouse_db)
with tab4:
  analysis_section_view.render(db)
with tab5:
  summary_view.render(warehouse_db)
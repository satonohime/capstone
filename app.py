import streamlit as st
import os
from dotenv import load_dotenv
from sqlalchemy import create_engine
from modules.predictions import pred_section_view
from modules.training import training_section_view
from modules.analysis import analysis_section_view

load_dotenv()

env_driver = os.getenv("DRIVER")
env_host = os.getenv("HOST")
env_database = os.getenv("DATABASE")

params = f"DRIVER={{{env_driver}}};SERVER={env_host};DATABASE={env_database};Trusted_Connection=yes"
db = create_engine(f"mssql+pyodbc:///?odbc_connect={params}")

#Main app logic
st.set_page_config(layout="wide")
st.title("Dashboard")

tab1, tab2, tab3 = st.tabs(["Predictions", "Training", "Analysis"])
with tab1:
    pred_section_view.render(db)
with tab2:
    training_section_view.render(db)
with tab3:
    analysis_section_view.render(db)




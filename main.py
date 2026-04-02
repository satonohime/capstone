import streamlit as st
import pandas as pd
import os
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv()

env_driver = os.getenv("DRIVER")
env_host = os.getenv("HOST")
env_database = os.getenv("DATABASE")

params = f"DRIVER={{{env_driver}}};SERVER={env_host};DATABASE={env_database};Trusted_Connection=yes"
db = create_engine(f"mssql+pyodbc:///?odbc_connect={params}")

def table_to_df(table_name):
    df = pd.read_sql_table(table_name, db)
    return df

#Main app logic
st.set_page_config(layout="wide")
st.title("Dashboard")

st.header("Upcoming Races")
upcoming_race_df = table_to_df("N_SCHEDULE")
st.dataframe(upcoming_race_df, width="stretch")


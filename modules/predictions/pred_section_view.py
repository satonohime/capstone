from datetime import datetime
import pandas as pd
import pyodbc
import streamlit as st

def fetch_upcoming_races(conn, year, monthday):
  query = """
    SELECT 
        r.Year,
        r.MonthDay,
        r.RaceNum,
        ISNULL(NULLIF(TRIM(r.Hondai), ''), N'無名のレース') AS Race_Name,
        r.JyoCD AS Racecourse_Code,
        r.CourseKubunCD AS Course_Type,
        r.GradeCD AS Grade,
        r.Kyori AS Distance
    FROM N_RACE r
    WHERE 
        ((r.Year > ?) 
        OR (r.Year = ? AND r.MonthDay >= ?))
        AND (r.Kyori > 0)
        AND (DataKubun = '2')
    GROUP BY r.Year, r.MonthDay, r.RaceNum, r.Hondai, r.JyoCD, r.CourseKubunCD, r.GradeCD, r.Kyori
    ORDER BY r.Year, r.MonthDay ASC;
    """
  return pd.read_sql(query, conn, params=(year, year, monthday))

@st.fragment
def render(db):
    st.title("Upcoming Races")
    st.caption(f"Current System Time: {datetime.now().strftime('%Y-%m-%d %H:%M')}")

    conn = db

    # Fetch all races scheduled from current time onward
    now = datetime.now()
    current_year = now.strftime('%Y')  # e.g., '2026'
    current_md = now.strftime('%m%d')
    races_df = fetch_upcoming_races(conn, current_year, current_md)

    st.dataframe(
      races_df,
      use_container_width=True,
      hide_index=True,
      column_config={
          "Year": st.column_config.TextColumn("Year"),
          "MonthDay": st.column_config.TextColumn("Month/Day"),
          "Race_Name": st.column_config.TextColumn("Race Name"),
          "Racecourse_code": "Track ID",
          "Distance": st.column_config.NumberColumn(
              "Distance", format="%d m"
          ),
      },
    )
from pathlib import Path

from sqlalchemy import create_engine, text
import os

def createEngine():
    env_driver = os.getenv("DRIVER")
    env_host = os.getenv("HOST")
    env_warehouse = os.getenv("WAREHOUSE_DB")
    params = f"DRIVER={{{env_driver}}};SERVER={env_host};DATABASE={env_warehouse};Trusted_Connection=yes"
    conn_str = f"mssql+pyodbc:///?odbc_connect={params}"
    engine = create_engine(conn_str)
    return engine

def clear_warehouse(engine):
    queries = [
        'TRUNCATE TABLE Fact_Results;',
        'TRUNCATE TABLE Dim_Race;',
        'TRUNCATE TABLE Dim_Horse;'
        'DROP VIEW v_ML_Training_Data'
    ]
    for query in queries:
        with engine.begin() as conn:
            conn.execute(text(query))

def run_sql_file(sql_file_path: str, engine):
  path = Path(sql_file_path)

  if not path.exists():
    raise FileNotFoundError(f"SQL file not found at: {path.resolve()}")

  with open(path, "r", encoding="utf-8") as file:
    sql_script = file.read()

  with engine.begin() as conn:
    conn.execute(text(sql_script))

  print(f"Successfully executed `{path.name}`.")

if __name__ == '__main__':
    engine = createEngine()
    clear_warehouse(engine)
    etl_dir = os.getenv("ETL_SCRIPT_DIR")
    run_sql_file(f'{etl_dir}/dim_horse_ETL.sql', engine)
    run_sql_file(f'{etl_dir}/dim_race_ETL.sql', engine)
    run_sql_file(f'{etl_dir}/fact_results_ETL.sql', engine)
    run_sql_file(f'{etl_dir}/training_view.sql', engine)
    

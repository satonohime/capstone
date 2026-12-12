import argparse
from decimal import Decimal
import os
import sys
import time
import urllib.parse

import pandas as pd
import sqlalchemy as sa


STRING_COLUMNS = {
    "Horse_Name",
    "Jockey_Name",
    "Trainer_Name",
    "Dominant_Running_Style",
    "Sire_Name",
    "Dam_Sire_Name",
}

# Map each dataset profile to its stored procedure name
STORED_PROC_MAP = {
    "standard": "[dbo].[sp_Get_Race_PreRace_Features]",
    "no_market": "[dbo].[sp_Get_Race_PreRace_Features_NoMarket]",
    "market_pedigree": "[dbo].[sp_Get_Race_PreRace_Features_Pedigree]",
    "no_market_pedigree": "[dbo].[sp_Get_Race_PreRace_Features_NoMarket_Pedigree]",
}


def get_engine() -> sa.Engine:
    """Builds a SQLAlchemy engine from environment variables with local defaults."""
    conn_str = os.getenv("DB_CONNECTION_STRING")
    if conn_str:
        return sa.create_engine(conn_str)

    server = os.getenv("DB_SERVER", "localhost")
    database = os.getenv("DB_NAME", "EDBWarehouse")
    driver = os.getenv("DB_DRIVER", "ODBC Driver 17 for SQL Server")

    odbc_params = (
        f"DRIVER={{{driver}}};"
        f"SERVER={server};"
        f"DATABASE={database};"
        "Trusted_Connection=yes;"
        "TrustServerCertificate=yes;"
    )
    quoted = urllib.parse.quote_plus(odbc_params)
    return sa.create_engine(f"mssql+pyodbc:///?odbc_connect={quoted}")


def downcast_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Converts SQL Decimal/float64 columns to float32 and int64 to int32."""
    for col in df.columns:
        if col in STRING_COLUMNS:
            df[col] = df[col].astype("string")
            continue

        if df[col].dtype == "object":
            sample = df[col].dropna().head(1)
            if not sample.empty and isinstance(sample.iloc[0], Decimal):
                df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")
            continue

        if pd.api.types.is_float_dtype(df[col]):
            df[col] = df[col].astype("float32")
        elif pd.api.types.is_integer_dtype(df[col]):
            if df[col].isna().any():
                df[col] = df[col].astype("float32")
            else:
                df[col] = df[col].astype("int32")

    return df


def main():
    parser = argparse.ArgumentParser(description="Extract pre-race ML features to Parquet.")
    parser.add_argument(
        "--dataset-type",
        type=str,
        choices=list(STORED_PROC_MAP.keys()),
        default="standard",
        help="Feature profile to extract",
    )
    parser.add_argument("--start-year", type=int, default=2016, help="First race year to extract")
    parser.add_argument("--end-year", type=int, default=2026, help="Last race year to extract")
    parser.add_argument("--filename", type=str, default=None, help="Optional custom output filename")
    args = parser.parse_args()

    output_dir = os.getenv("PARQUET_DIR") or os.path.dirname(os.path.abspath(__file__))
    os.makedirs(output_dir, exist_ok=True)

    filename = args.filename or f"prerace_features_{args.dataset_type}_{args.start_year}_{args.end_year}.parquet"
    final_path = os.path.join(output_dir, filename)
    temp_path = f"{final_path}.tmp"
    if args.filename and os.path.exists(final_path):
        print(f"[WARNING] Overwriting existing file: {final_path}")

    proc_name = STORED_PROC_MAP[args.dataset_type]

    t0 = time.perf_counter()
    print(f"[1/4] Connecting to SQL Server ({os.getenv('DB_NAME', 'EDBWarehouse')})...")
    engine = get_engine()

    query = sa.text(f"""
        EXEC {proc_name}
            @StartYear = :start_year,
            @EndYear   = :end_year
    """)

    print(f"[2/4] Executing {proc_name} [{args.dataset_type}] ({args.start_year}–{args.end_year})...")
    t_sql = time.perf_counter()
    with engine.connect() as conn:
        df = pd.read_sql(
            query,
            conn,
            params={"start_year": args.start_year, "end_year": args.end_year},
        )
    sql_sec = time.perf_counter() - t_sql
    print(f"      Retrieved {len(df):,} rows x {len(df.columns)} columns in {sql_sec:.2f}s.")

    if df.empty:
        print("[ERROR] Stored procedure returned 0 rows. Aborting Parquet write.")
        sys.exit(1)

    print("[3/4] Coercing SQL Decimals and downcasting numeric types to float32/int32...")
    df = downcast_dataframe(df)

    print(f"[4/4] Writing compressed Parquet ({filename})...")
    df.to_parquet(temp_path, index=False, engine="pyarrow", compression="snappy")
    os.replace(temp_path, final_path)

    size_mb = os.path.getsize(final_path) / (1024 * 1024)
    total_sec = time.perf_counter() - t0
    print(f"[DONE] Saved {filename} ({size_mb:.2f} MB) in {total_sec:.2f}s total.")


if __name__ == "__main__":
    main()
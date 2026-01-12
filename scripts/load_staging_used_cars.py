import os
import pandas as pd
from sqlalchemy import create_engine, text
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()

PG_USER = os.getenv("PG_USER")
PG_PASS = os.getenv("PG_PASS", "")
PG_HOST = os.getenv("PG_HOST", "localhost")
PG_PORT = os.getenv("PG_PORT", "5432")
PG_DB   = os.getenv("PG_DB", "used_cars")

CSV_PATH = Path(__file__).resolve().parents[1] / "data_raw" / "used_car_listings_raw.csv"

# Build connection URL (handle empty password)
if PG_PASS:
    url = f"postgresql+psycopg2://{PG_USER}:{PG_PASS}@{PG_HOST}:{PG_PORT}/{PG_DB}"
else:
    url = f"postgresql+psycopg2://{PG_USER}@{PG_HOST}:{PG_PORT}/{PG_DB}"

engine = create_engine(url, pool_pre_ping=True)
TABLE = "staging_used_cars"

chunksize = 50_000
first = true = True
rows = 0

for chunk in pd.read_csv(CSV_PATH, chunksize=chunksize, low_memory=False):
    # light normalization
    rename_map = {'make':'manufacturer','brand':'manufacturer','state_or_province':'state'}
    chunk = chunk.rename(columns=rename_map)

    for col in ['price','odometer','year']:
        if col in chunk.columns:
            chunk[col] = pd.to_numeric(chunk[col], errors='coerce')

    for col in ['posting_date','post_date','listed_date']:
        if col in chunk.columns:
            chunk[col] = pd.to_datetime(chunk[col], errors='coerce')

    mode = "replace" if first else "append"
    chunk.to_sql(TABLE, engine, if_exists=mode, index=False)
    rows += len(chunk)
    first = False

with engine.begin() as conn:
    conn.execute(text(f"""
    DO $$
    BEGIN
        IF NOT EXISTS (
            SELECT 1 FROM information_schema.columns
            WHERE table_name='{TABLE}' AND column_name='id'
        ) THEN
            ALTER TABLE {TABLE} ADD COLUMN id BIGSERIAL PRIMARY KEY;
        END IF;

        IF EXISTS (
            SELECT 1 FROM information_schema.columns
            WHERE table_name='{TABLE}' AND column_name='year'
        ) AND NOT EXISTS (
            SELECT 1 FROM information_schema.columns
            WHERE table_name='{TABLE}' AND column_name='age_years'
        ) THEN
            ALTER TABLE {TABLE} ADD COLUMN age_years INT;
            UPDATE {TABLE} SET age_years = EXTRACT(YEAR FROM CURRENT_DATE)::INT - year
            WHERE year IS NOT NULL AND year BETWEEN 1980 AND EXTRACT(YEAR FROM CURRENT_DATE)::INT + 1;
        END IF;

        IF EXISTS (
            SELECT 1 FROM information_schema.columns
            WHERE table_name='{TABLE}' AND column_name='odometer'
        ) AND NOT EXISTS (
            SELECT 1 FROM information_schema.columns
            WHERE table_name='{TABLE}' AND column_name='mileage_bucket'
        ) THEN
            ALTER TABLE {TABLE} ADD COLUMN mileage_bucket TEXT;
            UPDATE {TABLE}
            SET mileage_bucket = CASE
                WHEN odometer IS NULL THEN NULL
                WHEN odometer < 20000 THEN '<20k'
                WHEN odometer < 50000 THEN '20–50k'
                WHEN odometer < 100000 THEN '50–100k'
                WHEN odometer < 150000 THEN '100–150k'
                ELSE '150k+'
            END;
        END IF;
    END $$;
    """))

print(f"Loaded rows: {rows}")
print("Table ready:", TABLE)
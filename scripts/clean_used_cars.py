import os
import pandas as pd
import numpy as np
from sqlalchemy import create_engine, text
from dotenv import load_dotenv
from datetime import datetime

load_dotenv()

PG_USER = os.getenv("PG_USER", "najisibai")
PG_PASS = os.getenv("PG_PASS", "")
PG_HOST = os.getenv("PG_HOST", "localhost")
PG_PORT = os.getenv("PG_PORT", "5432")
PG_DB   = os.getenv("PG_DB", "used_cars")

if PG_PASS:
    url = f"postgresql+psycopg2://{PG_USER}:{PG_PASS}@{PG_HOST}:{PG_PORT}/{PG_DB}"
else:
    url = f"postgresql+psycopg2://{PG_USER}@{PG_HOST}:{PG_PORT}/{PG_DB}"

engine = create_engine(url, pool_pre_ping=True)
TABLE = "staging_used_cars"

# --- 1) read actual column names (preserve exact case) ---
with engine.begin() as conn:
    df_cols = pd.read_sql(
        text("SELECT column_name FROM information_schema.columns WHERE table_name=:t"),
        conn, params={"t": TABLE}
    )

actual_cols = [c for c in df_cols["column_name"].tolist()]
lower_to_actual = {c.lower(): c for c in actual_cols}  # map lower -> actual

def actual_name_for(*candidates_lower):
    """Return actual column name (with correct case) if any candidate exists."""
    for c in candidates_lower:
        if c in lower_to_actual:
            return lower_to_actual[c]
    return None

# Canonical -> ordered candidate names (lowercase)
aliases = {
    "manufacturer": ["manufacturer","make","brand","maker","company"],
    "model":        ["model","model_name","car_model"],
    "year":         ["year","model_year","yr"],
    "price":        ["price","list_price","asking_price","usd_price"],
    "odometer":     ["odometer","mileage","miles","km","kilometers"],
    "state":        ["state","state_or_province","region","province"],
    "title_status": ["title_status","title","title_state"],
    "transmission": ["transmission","gearbox"],
    "fuel":         ["fuel","fuel_type"],
    "drive":        ["drive","drivetrain","drive_type"],
    "type":         ["type","body_type"],
    "condition":    ["condition","vehicle_condition"],
    "posting_date": ["posting_date","post_date","listed_date","date"],
    "lat":          ["lat","latitude"],
    "long":         ["long","lng","longitude"],
    "id":           ["id","listing_id","row_id"]
}

# --- 2) build SELECT with properly quoted identifiers ---
select_parts = []
for canon, cands in aliases.items():
    src_actual = actual_name_for(*[c.lower() for c in cands])
    if src_actual:
        select_parts.append(f"\"{src_actual}\" AS {canon}")  # quote actual name
    else:
        select_parts.append(f"NULL AS {canon}")

select_sql = f"SELECT {', '.join(select_parts)} FROM {TABLE}"

# --- 3) read data ---
with engine.begin() as conn:
    df = pd.read_sql(text(select_sql), conn)

# --- 4) normalize text fields ---
def norm_str(s):
    if pd.isna(s): return None
    return str(s).strip().lower()

text_cols = ["manufacturer","model","state","title_status","transmission","fuel","drive","type","condition"]
for c in text_cols:
    if c in df.columns:
        df[c] = df[c].map(norm_str)

# Manufacturer normalization
make_map = {
    "vw":"volkswagen","chevy":"chevrolet","chev":"chevrolet","benz":"mercedes-benz",
    "mercedes":"mercedes-benz","mb":"mercedes-benz","bwm":"bmw","land rover":"land-rover",
    "range rover":"land-rover","alfa romeo":"alfa-romeo"
}
def normalize_make(x):
    if x is None: return None
    x = x.replace("_"," ").replace("-"," ").strip()
    x = " ".join(x.split())
    xl = x.lower()
    return make_map.get(xl, xl)
if "manufacturer" in df.columns:
    df["manufacturer"] = df["manufacturer"].map(normalize_make)

# --- 5) numeric coercions ---
for c in ["price","odometer","year","lat","long"]:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

# posting date
if "posting_date" in df.columns:
    df["posting_date"] = pd.to_datetime(df["posting_date"], errors="coerce")

# age
YEAR_NOW = datetime.now().year
if "year" in df.columns:
    df["age_years"] = YEAR_NOW - df["year"]
else:
    df["age_years"] = np.nan

# mileage bucket
if "odometer" in df.columns:
    bins = [-1, 20000, 50000, 100000, 150000, 10**9]
    labels = ["<20k","20–50k","50–100k","100–150k","150k+"]
    df["mileage_bucket"] = pd.cut(df["odometer"], bins=bins, labels=labels)

# --- 6) basic filters ---
if "year" in df.columns:
    df = df[df["year"].between(1985, YEAR_NOW+1, inclusive="both")]
if "price" in df.columns:
    df = df[df["price"].between(1000, 200000, inclusive="both")]
if "odometer" in df.columns:
    df = df[df["odometer"].between(0, 400000, inclusive="both")]

# --- 7) extra features ---
if "price" in df.columns:
    df["log_price"] = np.where(df["price"]>0, np.log(df["price"]), np.nan)
if "odometer" in df.columns:
    df["miles_per_year"] = np.where(df["age_years"]>0, df["odometer"]/df["age_years"], np.nan)

# --- 8) write cleaned table ---
with engine.begin() as conn:
    conn.execute(text("DROP TABLE IF EXISTS cleaned_used_cars"))
    df.to_sql("cleaned_used_cars", conn, if_exists="replace", index=False)
    conn.execute(text("""
        DO $$
        BEGIN
            IF NOT EXISTS (SELECT 1 FROM pg_indexes WHERE tablename='cleaned_used_cars' AND indexname='idx_cuc_make') THEN
                CREATE INDEX idx_cuc_make ON cleaned_used_cars (manufacturer);
            END IF;
            IF NOT EXISTS (SELECT 1 FROM pg_indexes WHERE tablename='cleaned_used_cars' AND indexname='idx_cuc_year') THEN
                CREATE INDEX idx_cuc_year ON cleaned_used_cars (year);
            END IF;
            IF NOT EXISTS (SELECT 1 FROM pg_indexes WHERE tablename='cleaned_used_cars' AND indexname='idx_cuc_state') THEN
                CREATE INDEX idx_cuc_state ON cleaned_used_cars (state);
            END IF;
        END $$;
    """))

print("cleaned_used_cars ready. rows:", len(df))
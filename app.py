import os, math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sqlalchemy import create_engine, text
from dotenv import load_dotenv
from io import BytesIO
from reportlab.lib.pagesizes import LETTER
from reportlab.pdfgen import canvas

# ---------- State mapping (abbr -> full name) ----------
STATE_ABBR = {
    'al':'Alabama','ak':'Alaska','az':'Arizona','ar':'Arkansas','ca':'California','co':'Colorado','ct':'Connecticut','de':'Delaware','fl':'Florida','ga':'Georgia','hi':'Hawaii','id':'Idaho','il':'Illinois','in':'Indiana','ia':'Iowa','ks':'Kansas','ky':'Kentucky','la':'Louisiana','me':'Maine','md':'Maryland','ma':'Massachusetts','mi':'Michigan','mn':'Minnesota','ms':'Mississippi','mo':'Missouri','mt':'Montana','ne':'Nebraska','nv':'Nevada','nh':'New Hampshire','nj':'New Jersey','nm':'New Mexico','ny':'New York','nc':'North Carolina','nd':'North Dakota','oh':'Ohio','ok':'Oklahoma','or':'Oregon','pa':'Pennsylvania','ri':'Rhode Island','sc':'South Carolina','sd':'South Dakota','tn':'Tennessee','tx':'Texas','ut':'Utah','vt':'Vermont','va':'Virginia','wa':'Washington','wv':'West Virginia','wi':'Wisconsin','wy':'Wyoming','dc':'District of Columbia'
}

# ---------------- Page setup ----------------
st.set_page_config(page_title="Used Car Valuation", layout="wide")
st.title("🚗 Used Car Valuation")
st.caption("Estimate value and understand the impact of mileage & age. Data: Postgres table `cleaned_used_cars`.")

# ---------------- Env / DB ----------------
load_dotenv()
PG_USER = os.getenv("PG_USER", "postgres")
PG_PASS = os.getenv("PG_PASS", "")
PG_HOST = os.getenv("PG_HOST", "localhost")
PG_PORT = os.getenv("PG_PORT", "5432")
PG_DB   = os.getenv("PG_DB", "used_cars")

def _conn_url():
    if PG_PASS:
        return f"postgresql+psycopg2://{PG_USER}:{PG_PASS}@{PG_HOST}:{PG_PORT}/{PG_DB}"
    return f"postgresql+psycopg2://{PG_USER}@{PG_HOST}:{PG_PORT}/{PG_DB}"

@st.cache_resource(show_spinner=False)
def get_engine():
    return create_engine(_conn_url(), pool_pre_ping=True)

# ---------------- Data load ----------------
@st.cache_data(show_spinner=True, ttl=3600)
def load_data():
    sql = """
        SELECT manufacturer, model, year, price, odometer, age_years, state
        FROM cleaned_used_cars
    """
    df = pd.read_sql(text(sql), get_engine())
    # Reasonable ranges (match your cleaning)
    df = df.dropna(subset=["price","age_years","odometer"])
    df = df[
        df["price"].between(1000, 200000, inclusive="both") &
        df["odometer"].between(0, 400000, inclusive="both") &
        df["age_years"].between(0, 50, inclusive="both")
    ]
    # Normalize make strings
    df["manufacturer"] = df["manufacturer"].astype(str).str.strip().str.lower()
    df["model"] = df["model"].astype(str).str.strip().str.lower()
    df["state"] = df["state"].astype(str).str.strip().str.lower()
    df["state_full"] = df["state"].map(STATE_ABBR).fillna(df["state"].str.upper())
    return df

df = load_data()

# ---------------- Helpers ----------------
def bootstrap_slope_pct(df_in: pd.DataFrame, xcol: str, step: float, B: int = 1500, seed: int = 42):
    """
    Return (% estimate, % low, % high) for change in price per 'step' of xcol,
    via bootstrap of the simple slope in log(price) ~ x.
    """
    rng = np.random.default_rng(seed)
    d = df_in[[xcol, "price"]].dropna().copy()
    if len(d) < 100:
        return np.nan, np.nan, np.nan

    d["log_price"] = np.log(d["price"])
    x = d[xcol].to_numpy()
    y = d["log_price"].to_numpy()
    n = len(d)
    if np.var(x) == 0:
        return np.nan, np.nan, np.nan

    slopes = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, n)
        xb, yb = x[idx], y[idx]
        vx = np.var(xb)
        slopes[b] = 0.0 if vx == 0 else np.cov(xb, yb, bias=True)[0,1] / vx

    pct = 100*(np.exp(slopes*step) - 1)
    est = float(np.median(pct))
    lo, hi = np.percentile(pct, [2.5, 97.5])
    return est, float(lo), float(hi)

def beta_from_pct(pct, step):
    if np.isnan(pct): return 0.0
    return math.log(1 + pct/100.0) / step

def make_pdf_summary(**vals) -> bytes:
    buf = BytesIO()
    c = canvas.Canvas(buf, pagesize=LETTER)
    w, h = LETTER
    y = h - 72

    c.setFont("Helvetica-Bold", 14); c.drawString(72, y, "Used Car Valuation"); y -= 24
    c.setFont("Helvetica", 11)
    c.drawString(72, y, f"Make: {vals['make']}   Model: {vals['model'] or '(any)'}   State: {vals['state'] or '(any)'}"); y -= 18
    c.drawString(72, y, f"Inputs: age={vals['age']} yrs, mileage={vals['miles']:,} mi"); y -= 18
    c.drawString(72, y, f"Estimated price: ${vals['pred']:,.0f}  (≈ ${vals['lo']:,.0f} to ${vals['hi']:,.0f})"); y -= 18
    c.drawString(72, y, f"Effect: {vals['pct10k']:.2f}% per +10k miles  |  {vals['pctyr']:.2f}% per +1 year"); y -= 18
    c.drawString(72, y, f"CIs:    [{vals['pct10k_lo']:.2f}%, {vals['pct10k_hi']:.2f}%]   |   [{vals['pctyr_lo']:.2f}%, {vals['pctyr_hi']:.2f}%]"); y -= 24
    c.setFont("Helvetica-Oblique", 10)
    c.drawString(72, y, "Notes: Effects estimated via bootstrap on your filtered subset; absolute brand medians are not value-retention.")
    c.showPage(); c.save()
    return buf.getvalue()

# ---------------- Inputs (Product form) ----------------
st.subheader("Enter vehicle details")

col_left, col_right = st.columns([2,2], gap="large")

# --- Make selector with search filter ---
with col_left:
    st.caption("Make")
    make_query = st.text_input("Search make", placeholder="type to filter makes", label_visibility="collapsed")
    makes_all = sorted(df["manufacturer"].dropna().unique().tolist())
    makes_disp = [m.title() for m in makes_all]
    if make_query:
        filt = [i for i, m in enumerate(makes_disp) if make_query.lower() in m.lower()]
        makes_all = [makes_all[i] for i in filt]
        makes_disp = [makes_disp[i] for i in filt]
    make_idx = 0 if not makes_disp else min(5, len(makes_disp)-1)
    make_sel_disp = st.selectbox("Make", makes_disp, index=make_idx)
    make_sel = make_sel_disp.lower()

# --- State selector (full names) with search filter ---
with col_right:
    st.caption("State")
    state_query = st.text_input("Search state", placeholder="type to filter states", label_visibility="collapsed")
    states_all = sorted(df["state"].dropna().unique().tolist())
    states_disp = [STATE_ABBR.get(s, s.upper()) for s in states_all]
    # Keep parallel lists in same order
    pairs = sorted(zip(states_disp, states_all), key=lambda x: x[0])
    if state_query:
        pairs = [p for p in pairs if state_query.lower() in p[0].lower()]
    states_disp = [p[0] for p in pairs]
    states_all  = [p[1] for p in pairs]
    state_sel_disp = st.selectbox("State (optional)", ["(Any)"] + states_disp, index=0)
    state_sel = None if state_sel_disp == "(Any)" else states_all[states_disp.index(state_sel_disp)]

# --- Model selector, dependent on make ---
model_pool = sorted(df.loc[df["manufacturer"]==make_sel, "model"].dropna().unique().tolist())
models_disp = [m.title() for m in model_pool]
st.caption("Model")
model_query = st.text_input("Search model", placeholder="type to filter models", label_visibility="collapsed")
if model_query:
    filt = [i for i, m in enumerate(models_disp) if model_query.lower() in m.lower()]
    model_pool = [model_pool[i] for i in filt]
    models_disp = [models_disp[i] for i in filt]
model_sel_disp = st.selectbox("Model (optional)", ["(Any)"] + models_disp, index=0)
model_sel = None if model_sel_disp == "(Any)" else model_pool[models_disp.index(model_sel_disp)]

# --- Numeric inputs styled as number fields (cleaner than sliders) ---
col_age, col_miles = st.columns(2, gap="large")
with col_age:
    age_input = st.number_input("Age (years)", min_value=0, max_value=30, value=6, step=1, help="Vehicle age in whole years")
with col_miles:
    miles_input = st.number_input("Mileage (miles)", min_value=0, max_value=300_000, value=60_000, step=1_000, format="%d", help="Total odometer miles")

# --- Comparable window toggle ---
comp_toggle = st.toggle("Use comparable window (3–10 yrs, 20k–150k miles)", value=True)

# ---------------- Build personalized subset ----------------
sub = df[df["manufacturer"] == make_sel].copy()
if model_sel:
    sub = sub[sub["model"] == model_sel]
if state_sel:
    sub = sub[sub["state"] == state_sel]
if comp_toggle:
    sub = sub[sub["age_years"].between(3, 10, inclusive="both")]
    sub = sub[sub["odometer"].between(20_000, 150_000, inclusive="both")]
# Fallback if too small:
if len(sub) < 100:
    sub = df[df["manufacturer"] == make_sel].copy()

# ---------------- Headline effects on the subset ----------------
miles_est, miles_lo, miles_hi = bootstrap_slope_pct(sub, "odometer", 10_000)
age_est,   age_lo,   age_hi   = bootstrap_slope_pct(sub, "age_years", 1.0)

c1, c2, c3 = st.columns(3)
c1.metric("Subset rows", f"{len(sub):,}")
c2.metric("% per +10k miles", f"{miles_est:.2f}%", f"{miles_lo:.2f}% to {miles_hi:.2f}%")
c3.metric("% per +1 year",    f"{age_est:.2f}%",   f"{age_lo:.2f}% to {age_hi:.2f}%")

st.divider()

# ---------------- Price estimate + CI at inputs ----------------
st.subheader("Estimated price at your inputs")
# Baseline from subset medians
base_age   = float(sub["age_years"].median())
base_miles = float(sub["odometer"].median())
base_price = float(sub["price"].median())

beta_age   = beta_from_pct(age_est, 1.0)
beta_miles = beta_from_pct(miles_est, 10_000.0)

delta_age   = age_input   - base_age
delta_miles = miles_input - base_miles

log_pred = math.log(base_price) + beta_age*delta_age + beta_miles*delta_miles
pred_price = math.exp(log_pred)

# Simple CI by plugging slope bounds
beta_age_lo,   beta_age_hi   = beta_from_pct(age_lo, 1.0),       beta_from_pct(age_hi, 1.0)
beta_miles_lo, beta_miles_hi = beta_from_pct(miles_lo, 10_000.0), beta_from_pct(miles_hi, 10_000.0)
log_lo = math.log(base_price) + beta_age_hi*delta_age + beta_miles_hi*delta_miles
log_hi = math.log(base_price) + beta_age_lo*delta_age + beta_miles_lo*delta_miles
pred_lo, pred_hi = math.exp(log_lo), math.exp(log_hi)

pc1, pc2, pc3 = st.columns(3)
pc1.metric("Your inputs", f"{age_input} yrs, {miles_input:,} mi")
pc2.metric("Baseline (subset medians)", f"{int(base_age)} yrs, {int(base_miles):,} mi")
pc3.metric("Estimated price", f"${pred_price:,.0f}")

st.caption(f"Approx interval: ${pred_lo:,.0f} → ${pred_hi:,.0f} (from bootstrap slope bounds; not a full predictive model).")

# PDF download
pdf_bytes = make_pdf_summary(
    make=make_sel, model=model_sel, state=None if state_sel=="(any)" else state_sel,
    age=age_input, miles=miles_input,
    pred=pred_price, lo=pred_lo, hi=pred_hi,
    pct10k=miles_est, pct10k_lo=miles_lo, pct10k_hi=miles_hi,
    pctyr=age_est, pctyr_lo=age_lo, pctyr_hi=age_hi
)
st.download_button("Download valuation PDF", data=pdf_bytes, file_name="valuation.pdf", mime="application/pdf")

st.divider()

# ---------------- Exploration (optional visuals) ----------------
with st.expander("Exploration: mileage & age charts"):
    colA, colB = st.columns(2, gap="large")

    with colA:
        st.subheader("Average price by mileage bucket")
        bins = [0, 20_000, 50_000, 100_000, 150_000, 200_000, 300_000, 400_000]
        labels = ["0–20k", "20–50k", "50–100k", "100–150k", "150–200k", "200–300k", "300–400k"]
        sub["miles_bin"] = pd.cut(sub["odometer"], bins=bins, labels=labels, include_lowest=True)
        mv = (sub.groupby("miles_bin", observed=True)
                   .agg(avg_price=("price","mean"), n=("price","size"))
                   .reset_index())
        fig, ax = plt.subplots()
        ax.plot(mv["miles_bin"].astype(str), mv["avg_price"], marker="o")
        ax.set_xlabel("Mileage bucket"); ax.set_ylabel("Average price (USD)")
        ax.set_title("Average price drops as mileage increases")
        ax.grid(True, axis="y", linestyle=":", linewidth=0.7)
        st.pyplot(fig)
        mv["avg_price"] = mv["avg_price"].round(0).astype("Int64")
        st.dataframe(mv, use_container_width=True)

    with colB:
        st.subheader("Average price by age (years)")
        av = (sub.groupby(sub["age_years"].astype(int))
                     .agg(avg_price=("price","mean"), n=("price","size"))
                     .reset_index().rename(columns={"age_years":"age"}))
        fig2, ax2 = plt.subplots()
        ax2.plot(av["age"], av["avg_price"], marker="o")
        ax2.set_xlabel("Age (years)"); ax2.set_ylabel("Average price (USD)")
        ax2.set_title("Average price by vehicle age")
        ax2.grid(True, axis="y", linestyle=":", linewidth=0.7)
        st.pyplot(fig2)
        ref_tbl = av[av["age"].isin([3,5,10])].copy()
        ref_tbl["avg_price"] = ref_tbl["avg_price"].round(0).astype("Int64")
        st.dataframe(ref_tbl.rename(columns={"age":"ref_age_yrs"}), use_container_width=True)

with st.expander("Brand comparison (absolute medians, not retention)"):
    st.write("Filtering to **3–10 years** and **20k–150k miles** for a fairer comparison. Bars show median prices with sample sizes.")
    win = df[df["age_years"].between(3,10, inclusive="both") & df["odometer"].between(20_000,150_000, inclusive="both")]
    agg = (win.groupby("manufacturer")
              .agg(median_price=("price","median"), n=("price","size"))
              .sort_values("n", ascending=False).head(10)
              .sort_values("median_price", ascending=False).reset_index())
    if not agg.empty:
        fig3, ax3 = plt.subplots(figsize=(8,6))
        ax3.barh(agg["manufacturer"], agg["median_price"])
        ax3.set_xlabel("Median price (USD)")
        ax3.set_title("Top 10 makes by volume — median prices in comparable window")
        ax3.invert_yaxis()
        for i,(val,cnt) in enumerate(zip(agg["median_price"], agg["n"])):
            ax3.text(val, i, f"  n={cnt}", va="center")
        st.pyplot(fig3)
        agg["median_price"] = agg["median_price"].round(0).astype("Int64")
        st.dataframe(agg, use_container_width=True)
    else:
        st.info("Not enough data for brand comparison with the current filters.")

st.divider()
st.markdown("**Notes**: Headline % effects use simple log-price slopes with bootstrap CIs. Brand chart shows absolute medians; true retention requires MSRP baselines.")
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

st.set_page_config(
    page_title="Traffic & Accident Risk Analytics",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent.parent
FEATURE_FILE = BASE_DIR / "data" / "processed" / "feature_engineered.csv"

SEVERITY_ORDER = [
    "Not_Injured", "Possible_Injury", "Minor_Injury",
    "Serious_Injury", "Fatal_Injury"
]

st.markdown("""
<style>
.main-header {font-size:2.1rem;font-weight:750;margin-bottom:.1rem}
.sub-header {color:#64748b;font-size:1rem;margin-bottom:1.1rem}
.insight-card {border:1px solid rgba(128,128,128,.25);border-radius:12px;padding:14px 16px;margin:7px 0}
</style>
""", unsafe_allow_html=True)


# --------------------------- Data ---------------------------
@st.cache_data(show_spinner="Loading processed crash records...")
def load_data(path_string):
    path = Path(path_string)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    available = pd.read_csv(path, nrows=0).columns.tolist()
    required = [
        "Crash_Year", "Crash_Month", "Crash_Hour",
        "Time_Period", "Severity_Target"
    ]
    missing = [c for c in required if c not in available]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    optional = [
        "Crash_ID", "Latitude", "Longitude", "Crash_Fatal_Fl",
        "Death_Cnt", "Tot_Injry_Cnt", "Rpt_Street_Name",
        "Rpt_Street_Desc", "Wthr_Cond_ID", "Light_Cond_ID",
        "Intrsct_Relat_ID", "Crash_DayOfWeek", "Is_Weekend", "City_ID"
    ]
    columns = [c for c in required + optional if c in available]
    data = pd.read_csv(path, usecols=columns, low_memory=False)

    numeric = [
        "Crash_Year", "Crash_Month", "Crash_Hour", "Latitude",
        "Longitude", "Death_Cnt", "Tot_Injry_Cnt",
        "Crash_DayOfWeek", "Is_Weekend", "City_ID"
    ]
    for col in numeric:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")

    for col in [
        "Severity_Target", "Time_Period", "Wthr_Cond_ID",
        "Light_Cond_ID", "Intrsct_Relat_ID"
    ]:
        if col in data.columns:
            data[col] = data[col].fillna("Unknown").astype(str)
    return data


def month_name(value):
    try:
        return pd.Timestamp(2000, int(value), 1).strftime("%b")
    except (ValueError, TypeError):
        return str(value)


def severity_order(data):
    present = data["Severity_Target"].dropna().astype(str).unique().tolist()
    return [x for x in SEVERITY_ORDER if x in present] + sorted(
        x for x in present if x not in SEVERITY_ORDER
    )


def top_value(series):
    values = series.dropna().astype(str)
    values = values[values.ne("Unknown")]
    if values.empty:
        return None, 0
    counts = values.value_counts()
    return str(counts.index[0]), int(counts.iloc[0])





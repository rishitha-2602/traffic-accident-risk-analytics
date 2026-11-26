from pathlib import Path
import traceback

import pandas as pd
import plotly.express as px
import streamlit as st

# ============================================================
# Traffic & Accident Risk Analytics
# Robust Streamlit dashboard
# ============================================================

st.set_page_config(
    page_title="Traffic & Accident Risk Analytics",
    page_icon="🚦",
    layout="wide",
)

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
DATA_FILE = PROJECT_DIR / "data" / "processed" / "feature_engineered.csv"

SEVERITY_ORDER = [
    "Not_Injured",
    "Possible_Injury",
    "Minor_Injury",
    "Serious_Injury",
    "Fatal_Injury",
]

st.markdown(
    """
    <style>
    .main-title {font-size: 2rem; font-weight: 750; margin-bottom: 0.15rem;}
    .subtitle {color: #64748b; margin-bottom: 1rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Loading crash records...")
def load_crash_data(csv_path: str) -> pd.DataFrame:
    """Load only columns that exist in the processed dataset."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find the processed dataset at: {path}\n"
            "Expected file: data/processed/feature_engineered.csv"
        )

    available = pd.read_csv(path, nrows=0).columns.tolist()
    wanted = [
        "Crash_ID", "Crash_Year", "Crash_Month", "Crash_Hour",
        "Crash_DayOfWeek", "Is_Weekend", "Time_Period",
        "Severity_Target", "Latitude", "Longitude", "City_ID",
        "Light_Cond_ID", "Wthr_Cond_ID", "Intrsct_Relat_ID",
        "Crash_Fatal_Fl", "Death_Cnt", "Tot_Injry_Cnt",
        "Rpt_Street_Name", "Rpt_Street_Desc",
    ]
    usecols = [column for column in wanted if column in available]
    if not usecols:
        raise ValueError("The CSV does not contain any recognized project columns.")

    data = pd.read_csv(path, usecols=usecols, low_memory=False)

    # Add optional columns with safe defaults so sections remain usable.
    defaults = {
        "Crash_Year": pd.NA,
        "Crash_Month": pd.NA,
        "Crash_Hour": pd.NA,
        "Crash_DayOfWeek": pd.NA,
        "Is_Weekend": pd.NA,
        "Time_Period": "Unknown",
        "Severity_Target": "Unknown",
        "Latitude": pd.NA,
        "Longitude": pd.NA,
        "City_ID": "Unknown",
        "Light_Cond_ID": "Unknown",
        "Wthr_Cond_ID": "Unknown",
        "Intrsct_Relat_ID": "Unknown",
        "Crash_Fatal_Fl": pd.NA,
        "Death_Cnt": pd.NA,
        "Tot_Injry_Cnt": pd.NA,
        "Rpt_Street_Name": "",
        "Rpt_Street_Desc": "",
        "Crash_ID": pd.NA,
    }
    for column, default in defaults.items():
        if column not in data.columns:
            data[column] = default

    numeric_columns = [
        "Crash_Year", "Crash_Month", "Crash_Hour", "Crash_DayOfWeek",
        "Is_Weekend", "Latitude", "Longitude", "Death_Cnt",
        "Tot_Injry_Cnt", "City_ID",
    ]
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    text_columns = [
        "Time_Period", "Severity_Target", "Light_Cond_ID",
        "Wthr_Cond_ID", "Intrsct_Relat_ID", "Rpt_Street_Name",
        "Rpt_Street_Desc",
    ]
    for column in text_columns:
        data[column] = data[column].fillna("Unknown").astype(str).str.strip()
        data.loc[data[column].eq(""), column] = "Unknown"

    return data


def month_label(value):
    try:
        return pd.Timestamp(year=2000, month=int(value), day=1).strftime("%b")
    except (ValueError, TypeError):
        return str(value)


def ordered_severities(frame):
    present = frame["Severity_Target"].dropna().astype(str).unique().tolist()
    return [x for x in SEVERITY_ORDER if x in present] + sorted(
        x for x in present if x not in SEVERITY_ORDER
    )


def safe_top(series):
    values = series.dropna().astype(str)
    values = values[~values.isin(["Unknown", "", "nan"])]
    if values.empty:
        return "Not available"
    return str(values.value_counts().index[0])


def valid_coordinates(frame):
    return frame[
        frame["Latitude"].between(-90, 90)
        & frame["Longitude"].between(-180, 180)
        & frame["Latitude"].notna()
        & frame["Longitude"].notna()
    ].copy()


def show_empty():
    st.warning("No records match the selected filters. Change or reset the filters.")


def show_bar(frame, x, title, x_label=None):
    if frame.empty:
        st.info("No data available for this chart.")
        return
    chart_data = frame[x].fillna("Unknown").astype(str).value_counts()
    chart_data = chart_data.rename_axis(x_label or x).reset_index(name="Crash records")
    fig = px.bar(chart_data, x=x_label or x, y="Crash records", title=title)
    fig.update_layout(xaxis_title=x_label or x, yaxis_title="Crash records")
    st.plotly_chart(fig, use_container_width=True)


try:
    df = load_crash_data(str(DATA_FILE))
except Exception as error:
    st.error("The dashboard could not load its processed dataset.")
    st.exception(error)
    st.info(
        "Check that this file exists relative to your project folder:\n\n"
        "`data/processed/feature_engineered.csv`"
    )
    st.stop()

if df.empty:
    st.error("The processed dataset is empty.")
    st.stop()

# Navigation
st.sidebar.title("🚦 Dashboard")
page = st.sidebar.radio(
    "Choose a section",
    [
        "Overview",
        "Geographic Hotspots",
        "Crash Pattern Analysis",
        "Risk Factor Analysis",
        "Machine Learning",
        "Road Safety Insights",
        "Ask the Data",
        "Crash Record Explorer",
        "About & Methodology",
    ],
)

st.sidebar.divider()
st.sidebar.subheader("Filters")

available_years = sorted(
    df["Crash_Year"].dropna().astype(int).unique().tolist()
)
available_months = sorted(
    df["Crash_Month"].dropna().astype(int).unique().tolist()
)
available_periods = sorted(
    df["Time_Period"].dropna().astype(str).unique().tolist()
)
available_severities = ordered_severities(df)

chosen_years = st.sidebar.multiselect(
    "Crash year", available_years, default=available_years
)
chosen_months = st.sidebar.multiselect(
    "Month",
    available_months,
    default=available_months,
    format_func=month_label,
)
chosen_periods = st.sidebar.multiselect(
    "Time period", available_periods, default=available_periods
)
chosen_severities = st.sidebar.multiselect(
    "Severity", available_severities, default=available_severities
)

filtered = df.copy()
if available_years:
    filtered = filtered[filtered["Crash_Year"].isin(chosen_years)]
if available_months:
    filtered = filtered[filtered["Crash_Month"].isin(chosen_months)]
if available_periods:
    filtered = filtered[filtered["Time_Period"].isin(chosen_periods)]
if available_severities:
    filtered = filtered[filtered["Severity_Target"].isin(chosen_severities)]

st.sidebar.caption(f"{len(filtered):,} of {len(df):,} records selected")
if st.sidebar.button("Reset all filters"):
    st.rerun()

st.markdown(
    '<div class="main-title">🚦 Traffic & Accident Risk Analytics</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="subtitle">Explore historical crash patterns, geographic '
    'concentrations, contributing conditions, and road-safety evidence.</div>',
    unsafe_allow_html=True,
)

total = len(filtered)
fatal_count = int(filtered["Severity_Target"].eq("Fatal_Injury").sum())
serious_count = int(filtered["Severity_Target"].eq("Serious_Injury").sum())
coordinate_data = valid_coordinates(filtered)

try:
    # --------------------------------------------------------
    # OVERVIEW
    # --------------------------------------------------------
    if page == "Overview":
        st.header("Traffic safety overview")
        st.write(
            "This dashboard supports transportation departments, municipal "
            "planning teams, and traffic-safety researchers in exploring "
            "historical crash records and identifying areas for further review."
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Crash records", f"{total:,}")
        c2.metric("Fatal-severity records", f"{fatal_count:,}")
        c3.metric("Serious-injury records", f"{serious_count:,}")
        c4.metric("Records with coordinates", f"{len(coordinate_data):,}")

        st.caption(
            "Severity metrics count crash records by the Severity_Target label; "
            "they do not represent the number of people injured or killed."
        )

        if filtered.empty:
            show_empty()
        else:
            left, right = st.columns(2)
            with left:
                yearly = (
                    filtered.dropna(subset=["Crash_Year"])
                    .groupby("Crash_Year")
                    .size()
                    .reset_index(name="Crash records")
                    .sort_values("Crash_Year")
                )
                if not yearly.empty:
                    fig = px.line(
                        yearly,
                        x="Crash_Year",
                        y="Crash records",
                        markers=True,
                        title="Crash records by year",
                    )
                    fig.update_xaxes(dtick=1)
                    st.plotly_chart(fig, use_container_width=True)
            with right:
                severity_counts = (
                    filtered["Severity_Target"]
                    .value_counts()
                    .rename_axis("Severity")
                    .reset_index(name="Crash records")
                )
                fig = px.bar(
                    severity_counts,
                    x="Severity",
                    y="Crash records",
                    title="Severity distribution",
                    category_orders={"Severity": ordered_severities(filtered)},
                )
                st.plotly_chart(fig, use_container_width=True)

            m1, m2, m3 = st.columns(3)
            month_counts = filtered["Crash_Month"].dropna().value_counts()
            period_counts = filtered["Time_Period"].value_counts()
            m1.metric(
                "Busiest month",
                month_label(month_counts.index[0]) if not month_counts.empty else "N/A",
            )
            m2.metric(
                "Most common time period",
                str(period_counts.index[0]) if not period_counts.empty else "N/A",
            )
            m3.metric(
                "Fatal-severity share",
                f"{(fatal_count / total * 100):.2f}%" if total else "0.00%",
            )
            st.info(
                "These are descriptive counts. Without traffic-volume or travel-"
                "exposure data, crash counts should not be interpreted as "
                "exposure-adjusted risk or proof of causation."
            )

    # --------------------------------------------------------
    # GEOGRAPHIC HOTSPOTS
    # --------------------------------------------------------
    elif page == "Geographic Hotspots":
        st.header("Geographic crash hotspots")
        if coordinate_data.empty:
            st.warning(
                "No valid latitude/longitude values are available in the selected records."
            )
        else:
            st.write(
                "Each point represents a recorded crash location. Dense areas "
                "show geographic concentrations in the selected records."
            )
            st.caption(
                f"Mapping {min(len(coordinate_data), 8000):,} sampled records "
                f"from {len(coordinate_data):,} records with valid coordinates."
            )
            map_sample = coordinate_data.sample(
                n=min(len(coordinate_data), 8000), random_state=42
            )
            st.map(map_sample[["Latitude", "Longitude"]].rename(
                columns={"Latitude": "lat", "Longitude": "lon"}
            ), use_container_width=True)

            if "City_ID" in coordinate_data.columns:
                city_counts = (
                    coordinate_data.groupby("City_ID")
                    .size()
                    .reset_index(name="Crash records")
                    .sort_values("Crash records", ascending=False)
                    .head(15)
                )
                city_counts["City_ID"] = city_counts["City_ID"].astype(str)
                fig = px.bar(
                    city_counts,
                    x="City_ID",
                    y="Crash records",
                    title="Top 15 city identifiers by recorded crashes",
                )
                st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "A high number of recorded crashes does not establish a high "
            "individual crash probability. Traffic exposure is not included."
        )

    # --------------------------------------------------------
    # CRASH PATTERNS
    # --------------------------------------------------------
    elif page == "Crash Pattern Analysis":
        st.header("Crash pattern analysis")
        if filtered.empty:
            show_empty()
        else:
            a, b = st.columns(2)
            with a:
                month_data = filtered.dropna(subset=["Crash_Month"]).copy()
                if not month_data.empty:
                    month_data["Month"] = month_data["Crash_Month"].map(month_label)
                    month_order = [
                        month_label(m) for m in range(1, 13)
                        if m in month_data["Crash_Month"].unique()
                    ]
                    counts = month_data["Month"].value_counts().reindex(
                        month_order, fill_value=0
                    ).rename_axis("Month").reset_index(name="Crash records")
                    fig = px.bar(
                        counts, x="Month", y="Crash records",
                        title="Crashes by month", category_orders={"Month": month_order}
                    )
                    st.plotly_chart(fig, use_container_width=True)

            with b:
                hour_data = filtered.dropna(subset=["Crash_Hour"])
                if not hour_data.empty:
                    counts = (
                        hour_data.groupby("Crash_Hour").size()
                        .reset_index(name="Crash records")
                        .sort_values("Crash_Hour")
                    )
                    fig = px.line(
                        counts, x="Crash_Hour", y="Crash records",
                        markers=True, title="Crashes by hour of day"
                    )
                    fig.update_xaxes(dtick=1)
                    st.plotly_chart(fig, use_container_width=True)

            c, d = st.columns(2)
            with c:
                show_bar(
                    filtered, "Crash_DayOfWeek",
                    "Crashes by day-of-week code", "Day-of-week code"
                )
            with d:
                show_bar(
                    filtered, "Time_Period",
                    "Crashes by time period", "Time period"
                )

            show_bar(
                filtered, "Is_Weekend",
                "Weekend vs. weekday records", "Weekend indicator"
            )

    # --------------------------------------------------------
    # RISK FACTORS
    # --------------------------------------------------------
    elif page == "Risk Factor Analysis":
        st.header("Recorded crash conditions")
        st.write(
            "Compare crash counts across recorded environmental and roadway "
            "conditions. These comparisons are descriptive associations, not "
            "causal effects."
        )
        factor_options = [
            ("Light_Cond_ID", "Lighting condition"),
            ("Wthr_Cond_ID", "Weather condition"),
            ("Intrsct_Relat_ID", "Intersection relationship"),
            ("Time_Period", "Time period"),
            ("Is_Weekend", "Weekend indicator"),
        ]
        for column, label in factor_options:
            st.subheader(label)
            show_bar(filtered, column, f"Crash records by {label}", label)

    # --------------------------------------------------------
    # MACHINE LEARNING
    # --------------------------------------------------------
    elif page == "Machine Learning":
        st.header("Machine learning evaluation")
        st.warning(
            "The figures below are the previously reported 2024 validation "
            "results. They are not 2025 final-test results."
        )
        metrics = pd.DataFrame(
            [
                ["Logistic Regression", 0.213827, 0.307475, 0.328767],
                ["Random Forest", 0.236822, 0.236364, 0.556746],
                ["HistGradientBoosting", 0.167948, 0.205025, 0.640486],
            ],
            columns=["Model", "Macro F1", "Balanced Accuracy", "Accuracy"],
        )
        st.dataframe(
            metrics.style.format({
                "Macro F1": "{:.3f}",
                "Balanced Accuracy": "{:.3f}",
                "Accuracy": "{:.3f}",
            }),
            use_container_width=True,
            hide_index=True,
        )
        fig = px.bar(
            metrics.melt(
                id_vars="Model",
                value_vars=["Macro F1", "Balanced Accuracy", "Accuracy"],
                var_name="Metric",
                value_name="Score",
            ),
            x="Model", y="Score", color="Metric", barmode="group",
            title="2024 validation model comparison",
        )
        fig.update_yaxes(range=[0, 1])
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("#### Interpretation and limitations")
        st.write(
            "- Random Forest had the highest Macro F1 among these three models "
            "on the reported 2024 validation set.\n"
            "- Overall accuracy alone can be misleading when severity classes "
            "are imbalanced.\n"
            "- Serious and fatal injury classes require careful class-wise "
            "evaluation; the classifier should not be used for safety-critical "
            "decisions.\n"
            "- Do not treat the model output as a causal explanation or a "
            "guarantee of future crash severity."
        )

    # --------------------------------------------------------
    # ROAD SAFETY INSIGHTS
    # --------------------------------------------------------
    elif page == "Road Safety Insights":
        st.header("Road safety review prompts")
        if filtered.empty:
            show_empty()
        else:
            st.write(
                "These observations can help prioritize further investigation. "
                "They are not proof that a condition caused a crash."
            )
            observations = [
                ("Most common lighting condition", safe_top(filtered["Light_Cond_ID"]),
                 "Review lighting conditions at locations with repeated crashes."),
                ("Most common weather condition", safe_top(filtered["Wthr_Cond_ID"]),
                 "Compare recurring patterns with local weather and roadway records."),
                ("Most common intersection relationship", safe_top(filtered["Intrsct_Relat_ID"]),
                 "Consider whether locations warrant an engineering or signal review."),
                ("Most common time period", safe_top(filtered["Time_Period"]),
                 "Review time-specific patterns alongside traffic-volume data."),
            ]
            for title, value, action in observations:
                with st.container(border=True):
                    st.markdown(f"**{title}:** {value}")
                    st.write(action)
            st.info(
                "A transportation agency should validate these prompts using "
                "field inspections, traffic exposure, roadway design, and "
                "additional safety data before taking action."
            )

    # --------------------------------------------------------
    # ASK THE DATA
    # --------------------------------------------------------
    elif page == "Ask the Data":
        st.header("Ask the Data")
        st.write(
            "This is a small rule-based helper for the currently filtered "
            "records. It is not a generative-AI assistant."
        )
        question = st.text_input(
            "Ask a question",
            placeholder="Example: Which severity occurs most often?",
        )
        if st.button("Answer question"):
            if filtered.empty:
                show_empty()
            elif not question.strip():
                st.warning("Enter a question first.")
            else:
                q = question.lower()
                if "severity" in q or "injury" in q or "fatal" in q:
                    st.write(
                        "Most common severity in the selected records: "
                        f"**{safe_top(filtered['Severity_Target'])}**."
                    )
                elif "month" in q:
                    counts = filtered["Crash_Month"].dropna().value_counts()
                    if counts.empty:
                        st.info("Month information is unavailable.")
                    else:
                        st.write(
                            "Month with the most selected records: "
                            f"**{month_label(counts.index[0])}**."
                        )
                elif "hour" in q or "time" in q:
                    counts = filtered["Crash_Hour"].dropna().value_counts()
                    if counts.empty:
                        st.info("Hour information is unavailable.")
                    else:
                        st.write(
                            f"Hour with the most selected records: "
                            f"**{int(counts.index[0])}:00**."
                        )
                elif "weather" in q:
                    st.write(
                        "Most common recorded weather condition: "
                        f"**{safe_top(filtered['Wthr_Cond_ID'])}**."
                    )
                elif "light" in q:
                    st.write(
                        "Most common recorded lighting condition: "
                        f"**{safe_top(filtered['Light_Cond_ID'])}**."
                    )
                elif "crash" in q or "total" in q or "how many" in q:
                    st.write(f"There are **{len(filtered):,}** selected crash records.")
                else:
                    st.info(
                        "I can answer basic questions about total crashes, "
                        "severity, month, hour, weather, and lighting."
                    )

    # --------------------------------------------------------
    # RECORD EXPLORER
    # --------------------------------------------------------
    elif page == "Crash Record Explorer":
        st.header("Crash record explorer")
        st.write("Search and inspect records in the currently selected dataset.")
        search_text = st.text_input(
            "Search street or record text",
            placeholder="Enter a street name or keyword",
        )
        view = filtered.copy()
        if search_text.strip():
            searchable = (
                view["Rpt_Street_Name"].astype(str) + " " +
                view["Rpt_Street_Desc"].astype(str)
            )
            view = view[searchable.str.contains(
                search_text.strip(), case=False, na=False
            )]
        st.caption(f"{len(view):,} matching records")
        display_columns = [
            "Crash_ID", "Crash_Year", "Crash_Month", "Crash_Hour",
            "Time_Period", "Severity_Target", "Latitude", "Longitude",
            "Rpt_Street_Name", "Rpt_Street_Desc",
        ]
        display_columns = [c for c in display_columns if c in view.columns]
        st.dataframe(
            view[display_columns].head(2000),
            use_container_width=True,
            hide_index=True,
        )
        csv_bytes = view[display_columns].to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download matching records as CSV",
            data=csv_bytes,
            file_name="filtered_crash_records.csv",
            mime="text/csv",
        )
        st.caption("The on-screen table is limited to the first 2,000 matching records.")

    # --------------------------------------------------------
    # ABOUT
    # --------------------------------------------------------
    elif page == "About & Methodology":
        st.header("About this project")
        st.markdown(
            """
            **Project:** Traffic & Accident Risk Analytics

            **Intended users:** Municipal transportation departments, city
            planning teams, and traffic-safety researchers.

            **Data scope:** Texas crash records for Dallas and Tarrant Counties
            from 2021–2025, as represented in the processed project dataset.

            **Workflow:** Explore crash counts, examine geographic patterns,
            compare recorded conditions, and review model evaluation results.
            """
        )
        st.subheader("Important limitations")
        st.markdown(
            """
            - Crash counts are not exposure-adjusted rates.
            - Observational patterns do not establish causation.
            - Missing or inaccurate location and condition fields can affect
              the analysis.
            - Model metrics must be interpreted by class, especially for
              serious and fatal outcomes.
            - The model is an analytical prototype, not a real-time warning
              system or a safety-critical decision tool.
            """
        )
        st.subheader("Data file")
        st.code(str(DATA_FILE))

except Exception as error:
    st.error("A dashboard section encountered an error.")
    st.exception(error)
    st.info(
        "Please copy the error shown above and share it. The error is displayed "
        "here intentionally so a blank page can be diagnosed."
    )

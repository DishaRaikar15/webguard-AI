
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from llm.root_cause_analysis import analyze_root_cause
from rag.retrieve import retrieve_incidents


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="WebGuard AI",
    page_icon="🛡️",
    layout="wide"
)

DATA_PATH = PROJECT_ROOT / "data" / "parsed_logs.csv"
ML_PATH = PROJECT_ROOT / "ML" / "outputs" / "final_ml_predictions.csv"
INCIDENTS_PATH = PROJECT_ROOT / "data" / "sample_incidents.json"


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_logs():
    if not DATA_PATH.exists():
        return pd.DataFrame()

    data = pd.read_csv(DATA_PATH)
    data.columns = [str(c).strip().lower() for c in data.columns]

    if "timestamp" in data.columns:
        data["timestamp"] = pd.to_datetime(
            data["timestamp"],
            errors="coerce"
        )

    for col in ["status", "response_time"]:
        if col in data.columns:
            data[col] = pd.to_numeric(
                data[col],
                errors="coerce"
            )

    return data


@st.cache_data
def load_predictions():
    if not ML_PATH.exists():
        return pd.DataFrame()

    data = pd.read_csv(ML_PATH)
    data.columns = [str(c).strip().lower() for c in data.columns]

    if "timestamp" in data.columns:
        data["timestamp"] = pd.to_datetime(
            data["timestamp"],
            errors="coerce"
        )

    for col in ["predicted_anomaly", "is_anomaly", "anomaly_score"]:
        if col in data.columns:
            data[col] = pd.to_numeric(
                data[col],
                errors="coerce"
            )

    return data


@st.cache_data
def load_incidents():
    if not INCIDENTS_PATH.exists():
        return []

    with INCIDENTS_PATH.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, dict):
        return data.get("incidents", [])

    return data if isinstance(data, list) else []


df = load_logs()
ml_df = load_predictions()


# --------------------------------------------------
# PREPARE LOG EVIDENCE BY MINUTE
# --------------------------------------------------

def unique_values(series, limit=10):
    if series is None:
        return []

    return (
        series.dropna()
        .astype(str)
        .drop_duplicates()
        .head(limit)
        .tolist()
    )


def build_minute_summary(logs):

    if logs.empty or "timestamp" not in logs.columns:
        return pd.DataFrame()

    required = {"status", "response_time"}

    if not required.issubset(logs.columns):
        return pd.DataFrame()

    working = logs.copy()

    working["_minute"] = (
        working["timestamp"].dt.floor("min")
    )

    working = working.dropna(subset=["_minute"])

    summaries = []

    for minute, group in working.groupby("_minute"):

        statuses = pd.to_numeric(
            group["status"],
            errors="coerce"
        )

        response_times = pd.to_numeric(
            group["response_time"],
            errors="coerce"
        )

        status_distribution = (
            statuses.dropna()
            .astype(int)
            .value_counts()
            .sort_index()
            .to_dict()
        )

        status_distribution = {
            str(key): int(value)
            for key, value in status_distribution.items()
        }

        summary = {
            "_minute": minute,

            "request_count": int(len(group)),

            "server_error_count": int(
                (statuses >= 500).sum()
            ),

            "avg_response_time": (
                float(response_times.mean())
                if response_times.notna().any()
                else None
            ),

            "max_response_time": (
                float(response_times.max())
                if response_times.notna().any()
                else None
            ),

            "status_distribution": status_distribution,

            "endpoints": unique_values(
                group["endpoint"]
                if "endpoint" in group.columns
                else None
            ),

            "methods": unique_values(
                group["method"]
                if "method" in group.columns
                else None
            ),

            "source_ips": unique_values(
                group["ip"]
                if "ip" in group.columns
                else None
            )
        }

        summaries.append(summary)

    return pd.DataFrame(summaries)


# --------------------------------------------------
# CONNECT ML PREDICTIONS WITH WEBSITE LOGS
# --------------------------------------------------

def build_combined_data(logs, predictions):

    if logs.empty or predictions.empty:
        return pd.DataFrame()

    required_columns = {
        "timestamp",
        "predicted_anomaly",
        "anomaly_type",
        "anomaly_score"
    }

    if not required_columns.issubset(predictions.columns):
        return pd.DataFrame()

    if "timestamp" not in logs.columns:
        return pd.DataFrame()

    log_summary = build_minute_summary(logs)

    if log_summary.empty:
        return pd.DataFrame()

    ml_data = predictions.copy()

    ml_data["_minute"] = (
        ml_data["timestamp"].dt.floor("min")
    )

    ml_data = ml_data.dropna(subset=["_minute"])

    combined = ml_data.merge(
        log_summary,
        on="_minute",
        how="left",
        indicator=True
    )

    combined["logs_matched"] = (
        combined["_merge"] == "both"
    )

    combined.drop(columns=["_merge"], inplace=True)

    return combined


combined_df = build_combined_data(df, ml_df)


# --------------------------------------------------
# DASHBOARD STYLING
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #080f1e;
    color: #e8f1ff;
}

[data-testid="stSidebar"] {
    background-color: #111d35;
}

h1, h2, h3 {
    color: #f0f6ff;
}

.metric-card {
    background: linear-gradient(135deg, #142746, #0c1930);
    border: 1px solid #29466d;
    border-radius: 14px;
    padding: 22px;
    min-height: 125px;
}

.metric-label {
    color: #a9c4e8;
    font-size: 15px;
}

.metric-value {
    color: #ffffff;
    font-size: 32px;
    font-weight: bold;
    margin-top: 10px;
}

.activity-card {
    background-color: #111e34;
    border: 1px solid #29405f;
    border-radius: 12px;
    padding: 16px;
    margin-bottom: 10px;
}

.welcome {
    background: linear-gradient(100deg, #102c50, #07529a);
    border: 1px solid #168bff;
    border-radius: 12px;
    padding: 20px;
    margin-top: 20px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.markdown("# 🛡️ WebGuard AI")
st.sidebar.caption("Website Failure Detection & RCA")
st.sidebar.divider()

section = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Live Logs",
        "Anomaly Detection",
        "AI Root Cause Analysis",
        "Incident History"
    ]
)

st.sidebar.divider()

if not df.empty:
    st.sidebar.success("🟢 Website Logs Loaded")
else:
    st.sidebar.warning("⚠️ Website Logs Not Found")

if not ml_df.empty:
    st.sidebar.success("🟢 ML Predictions Loaded")
else:
    st.sidebar.warning("⚠️ ML Predictions Not Found")

if not combined_df.empty:
    st.sidebar.info(
        f"Matched minutes: {int(combined_df['logs_matched'].sum())}"
        f" / {len(combined_df)}"
    )


# --------------------------------------------------
# SHARED ANOMALY DATA
# --------------------------------------------------

if not combined_df.empty:

    anomaly_df = combined_df[
        combined_df["predicted_anomaly"] == 1
    ].copy()

    anomaly_df = anomaly_df.sort_values(
        "anomaly_score",
        ascending=False
    )

else:
    anomaly_df = pd.DataFrame()


def get_display_columns(data):

    columns = [
        "timestamp",
        "anomaly_type",
        "anomaly_score",
        "predicted_anomaly",
        "request_count",
        "server_error_count",
        "avg_response_time",
        "max_response_time",
        "endpoints"
    ]

    return [col for col in columns if col in data.columns]


def select_anomaly(data):

    if data.empty:
        return None

    options = list(range(len(data)))

    selected = st.selectbox(
        "Select an ML-detected anomaly",
        options,
        format_func=lambda i: (
            f"{data.iloc[i]['timestamp']} | "
            f"{data.iloc[i]['anomaly_type']} | "
            f"Score: {data.iloc[i]['anomaly_score']:.5f}"
        )
    )

    return data.iloc[selected]


def prepare_anomaly_context(selected):

    return {
        "timestamp": str(selected["timestamp"]),

        "predicted_anomaly": int(
            selected["predicted_anomaly"]
        ),

        "anomaly_type": str(
            selected["anomaly_type"]
        ),

        "anomaly_score": float(
            selected["anomaly_score"]
        ),

        "request_count": int(
            selected["request_count"]
        ) if pd.notna(selected["request_count"]) else 0,

        "server_error_count": int(
            selected["server_error_count"]
        ) if pd.notna(selected["server_error_count"]) else 0,

        "average_response_time": selected["avg_response_time"],

        "maximum_response_time": selected["max_response_time"],

        "status_distribution": selected["status_distribution"],

        "affected_endpoints": selected["endpoints"],

        "http_methods": selected["methods"],

        "source_ips": selected["source_ips"]
    }


# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------

if section == "Overview":

    st.title("🛡️ WebGuard AI")

    st.caption(
        "AI-Based Website Failure Detection and Root Cause Analysis"
    )

    st.divider()

    if df.empty:

        st.error("Could not load data/parsed_logs.csv.")

    else:

        total_requests = len(df)

        server_errors = (
            int((df["status"] >= 500).sum())
            if "status" in df.columns
            else 0
        )

        avg_response = (
            df["response_time"].mean()
            if "response_time" in df.columns
            else None
        )

        total_anomalies = len(anomaly_df)

        c1, c2, c3, c4 = st.columns(4)

        with c1:

            st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-label">🌐 Total Requests</div>'
                f'<div class="metric-value">{total_requests:,}</div>'
                f'</div>',
                unsafe_allow_html=True
            )

        with c2:

            st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-label">🔴 HTTP 5xx Errors</div>'
                f'<div class="metric-value">{server_errors:,}</div>'
                f'</div>',
                unsafe_allow_html=True
            )

        with c3:

            response_text = (
                f"{avg_response:.3f} sec"
                if pd.notna(avg_response)
                else "N/A"
            )

            st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-label">⏱️ Avg Response Time</div>'
                f'<div class="metric-value">{response_text}</div>'
                f'</div>',
                unsafe_allow_html=True
            )

        with c4:

            st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-label">⚠️ ML Anomalies</div>'
                f'<div class="metric-value">{total_anomalies}</div>'
                f'</div>',
                unsafe_allow_html=True
            )

        chart_col, activity_col = st.columns([1.8, 1])

        with chart_col:

            st.subheader("📊 Website Traffic")

            if "timestamp" in df.columns:

                traffic = (
                    df.dropna(subset=["timestamp"])
                    .set_index("timestamp")
                )

                if not traffic.empty:

                    st.line_chart(
                        traffic.resample("1min")
                        .size()
                        .rename("Requests")
                    )

                else:
                    st.info("No valid timestamps found.")

        with activity_col:

            st.subheader("⚡ Recent Activity")

            for _, log in df.tail(5).iloc[::-1].iterrows():

                status = log.get("status", "Unknown")

                endpoint = log.get(
                    "endpoint",
                    "Website request"
                )

                icon = (
                    "🔴"
                    if pd.notna(status) and status >= 500
                    else "🟢"
                )

                st.markdown(
                    f'<div class="activity-card">'
                    f'{icon} <b>HTTP {status}</b><br>{endpoint}'
                    f'</div>',
                    unsafe_allow_html=True
                )

        st.markdown(
            '<div class="welcome">'
            '<h3>💡 Welcome to WebGuard AI!</h3>'
            'Monitor website behaviour, detect anomalies using '
            'machine learning, and investigate failures with '
            'RAG-powered AI root cause analysis.'
            '</div>',
            unsafe_allow_html=True
        )


# --------------------------------------------------
# LIVE LOGS
# --------------------------------------------------

elif section == "Live Logs":

    st.title("📋 Live Website Logs")

    if df.empty:

        st.error("Log data not found.")

    else:

        st.write(f"Total records: **{len(df):,}**")

        display_df = df.copy()

        if "endpoint" in df.columns:

            endpoints = (
                ["All"]
                + sorted(
                    df["endpoint"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )
            )

            chosen = st.selectbox(
                "Filter by endpoint",
                endpoints
            )

            if chosen != "All":

                display_df = display_df[
                    display_df["endpoint"].astype(str) == chosen
                ]

        st.dataframe(
            display_df.tail(100),
            use_container_width=True,
            hide_index=True
        )


# --------------------------------------------------
# ANOMALY DETECTION - MEMBER 2 ML OUTPUT
# --------------------------------------------------

elif section == "Anomaly Detection":

    st.title("⚠️ Anomaly Detection")

    st.caption(
        "Actual Isolation Forest predictions from Member 2"
    )

    if combined_df.empty:

        st.error(
            "Could not combine website logs and ML predictions. "
            "Check both CSV files and their columns."
        )

    else:

        total_predictions = len(combined_df)

        total_anomalies = len(anomaly_df)

        normal_records = (
            combined_df["predicted_anomaly"] == 0
        ).sum()

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Total ML Predictions",
            total_predictions
        )

        c2.metric(
            "Detected Anomalies",
            total_anomalies
        )

        c3.metric(
            "Normal Records",
            int(normal_records)
        )

        st.divider()

        st.subheader("Detected Anomalies")

        if anomaly_df.empty:

            st.success("No anomalies detected by the ML model.")

        else:

            anomaly_types = (
                ["All"]
                + sorted(
                    anomaly_df["anomaly_type"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )
            )

            selected_type = st.selectbox(
                "Filter by anomaly type",
                anomaly_types
            )

            display_anomalies = anomaly_df.copy()

            if selected_type != "All":

                display_anomalies = display_anomalies[
                    display_anomalies["anomaly_type"].astype(str)
                    == selected_type
                ]

            st.write(
                f"Showing **{len(display_anomalies)}** "
                "ML-detected anomalies."
            )

            st.dataframe(
                display_anomalies[get_display_columns(display_anomalies)],
                use_container_width=True,
                hide_index=True
            )

        st.divider()

        st.subheader("Anomaly Type Distribution")

        if not anomaly_df.empty:

            type_counts = (
                anomaly_df["anomaly_type"]
                .value_counts()
            )

            st.bar_chart(type_counts)


# --------------------------------------------------
# AI ROOT CAUSE ANALYSIS WITH RAG + LLM
# --------------------------------------------------

elif section == "AI Root Cause Analysis":

    st.title("🧠 AI Root Cause Analysis")

    st.caption(
        "Isolation Forest + ChromaDB RAG + Llama 3.2 1B using Ollama"
    )

    if combined_df.empty:

        st.error(
            "Website logs or ML predictions are unavailable."
        )

    elif anomaly_df.empty:

        st.success(
            "The ML model has not detected any anomalies."
        )

    else:

        st.write(
            f"Select one of the **{len(anomaly_df)}** "
            "anomalies detected by Member 2's ML model."
        )

        selected = select_anomaly(anomaly_df)

        if selected is not None:

            anomaly = prepare_anomaly_context(selected)

            st.divider()

            st.subheader("Selected Anomaly Details")

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Anomaly Type",
                anomaly["anomaly_type"]
            )

            c2.metric(
                "Anomaly Score",
                f"{anomaly['anomaly_score']:.5f}"
            )

            c3.metric(
                "Prediction",
                "Anomaly"
            )

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Requests in Minute",
                anomaly["request_count"]
            )

            c2.metric(
                "HTTP 5xx Errors",
                anomaly["server_error_count"]
            )

            avg_time = anomaly["average_response_time"]

            c3.metric(
                "Average Response Time",
                f"{avg_time:.3f} sec"
                if avg_time is not None and pd.notna(avg_time)
                else "N/A"
            )

            st.write("**Timestamp:**", anomaly["timestamp"])

            st.write(
                "**Affected Endpoints:**",
                ", ".join(anomaly["affected_endpoints"])
                if anomaly["affected_endpoints"]
                else "Not available"
            )

            st.write(
                "**HTTP Methods:**",
                ", ".join(anomaly["http_methods"])
                if anomaly["http_methods"]
                else "Not available"
            )

            st.write(
                "**HTTP Status Distribution:**",
                anomaly["status_distribution"]
            )

            st.write(
                "**Source IPs:**",
                ", ".join(anomaly["source_ips"])
                if anomaly["source_ips"]
                else "Not available"
            )

            # Show the actual website logs for this minute.

            st.subheader("Website Log Evidence")

            selected_minute = selected["_minute"]

            minute_logs = df[
                df["timestamp"].dt.floor("min") == selected_minute
            ]

            st.dataframe(
                minute_logs,
                use_container_width=True,
                hide_index=True
            )

            st.divider()

            if st.button(
                "🔍 Analyze Selected Anomaly",
                type="primary"
            ):

                # Build RAG search query from observed evidence.

                rag_query = (
                    f"Website anomaly of type {anomaly['anomaly_type']}. "
                    f"Timestamp: {anomaly['timestamp']}. "
                    f"Request count: {anomaly['request_count']}. "
                    f"HTTP 5xx error count: "
                    f"{anomaly['server_error_count']}. "
                    f"Average response time: "
                    f"{anomaly['average_response_time']}. "
                    f"Maximum response time: "
                    f"{anomaly['maximum_response_time']}. "
                    f"Status distribution: "
                    f"{anomaly['status_distribution']}. "
                    f"Affected endpoints: "
                    f"{anomaly['affected_endpoints']}."
                )

                related_incidents = []

                try:

                    # STEP 1: RAG RETRIEVAL

                    with st.spinner(
                        "Searching historical incidents using RAG..."
                    ):

                        related_incidents = retrieve_incidents(
                            rag_query,
                            top_k=3
                        )

                    st.subheader(
                        "📚 Retrieved Historical Incidents"
                    )

                    if related_incidents:

                        st.success(
                            f"Retrieved {len(related_incidents)} "
                            "similar historical incidents."
                        )

                        for incident in related_incidents:

                            incident_id = incident.get(
                                "incident_id",
                                "Unknown incident"
                            )

                            distance = incident.get(
                                "similarity_distance"
                            )

                            with st.expander(
                                f"📄 {incident_id}"
                            ):

                                st.write(
                                    "**Source:**",
                                    incident.get("source", "Unknown")
                                )

                                if distance is not None:

                                    st.write(
                                        "**Similarity Distance:**",
                                        round(distance, 4)
                                    )

                                st.text(
                                    incident.get(
                                        "historical_incident",
                                        "No incident details available."
                                    )
                                )

                    else:

                        st.warning(
                            "No historical incidents retrieved. "
                            "The LLM will analyze the current anomaly "
                            "without historical context."
                        )

                    # STEP 2: LLM ANALYSIS

                    with st.spinner(
                        "Llama 3.2 is analyzing the anomaly "
                        "and historical incidents..."
                    ):

                        result = analyze_root_cause(
                            anomaly,
                            related_incidents
                        )

                    st.divider()

                    st.subheader("🎯 Probable Root Cause")

                    st.write(
                        result.get(
                            "probable_root_cause",
                            "No root cause returned."
                        )
                    )

                    st.subheader("📖 Explanation")

                    st.write(
                        result.get(
                            "explanation",
                            "No explanation returned."
                        )
                    )

                    st.subheader("🔎 Supporting Evidence")

                    evidence = result.get(
                        "supporting_evidence",
                        []
                    )

                    if evidence:

                        for item in evidence:
                            st.write(f"• {item}")

                    else:
                        st.info("No supporting evidence returned.")

                    st.subheader("🛠️ Recommended Actions")

                    actions = result.get(
                        "recommended_actions",
                        []
                    )

                    if actions:

                        for item in actions:
                            st.write(f"• {item}")

                    else:
                        st.info("No recommended actions returned.")

                except Exception as exc:

                    st.error(
                        f"Analysis failed: {exc}"
                    )


# --------------------------------------------------
# INCIDENT HISTORY
# --------------------------------------------------

elif section == "Incident History":

    st.title("🕒 Incident History")

    try:

        incidents = load_incidents()

        if not incidents:

            st.info(
                "No sample historical incidents are available."
            )

        else:

            st.write(
                f"Loaded **{len(incidents)}** sample historical incidents."
            )

            for number, incident in enumerate(
                incidents,
                start=1
            ):

                title = incident.get(
                    "incident",
                    "Historical incident"
                )

                with st.expander(
                    f"{number}. {title}"
                ):

                    st.write(
                        "**Cause:**",
                        incident.get("cause", "Not specified")
                    )

                    st.write(
                        "**Solution:**",
                        incident.get("solution", "Not specified")
                    )

    except json.JSONDecodeError as exc:

        st.error(
            f"Incident history file is invalid JSON: {exc}"
        )



import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from llm.root_cause_analysis import analyze_root_cause


DATA_PATH = PROJECT_ROOT / "data" / "parsed_logs.csv"

INCIDENTS_PATH = (
    PROJECT_ROOT / "data" / "sample_incidents.json"
)

ML_PREDICTIONS_PATH = (
    PROJECT_ROOT / "data" / "final_ml_predictions.csv"
)


# ==================================================
# 2. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="WebGuard AI",
    page_icon="🛡️",
    layout="wide"
)


# ==================================================
# 3. DATA LOADING FUNCTIONS
# ==================================================

@st.cache_data
def load_logs():

    if not DATA_PATH.exists():
        return pd.DataFrame()

    data = pd.read_csv(DATA_PATH)

    timestamp_col = find_column(
        data,
        ["timestamp", "time", "datetime", "date"]
    )

    if timestamp_col:

        data[timestamp_col] = pd.to_datetime(
            data[timestamp_col],
            errors="coerce"
        )

        data = data.dropna(
            subset=[timestamp_col]
        ).copy()

        data["_timestamp"] = data[timestamp_col]

        data["_minute"] = (
            data["_timestamp"].dt.floor("min")
        )

    return data


@st.cache_data
def load_ml_predictions():

    if not ML_PREDICTIONS_PATH.exists():
        return pd.DataFrame()

    data = pd.read_csv(
        ML_PREDICTIONS_PATH
    )

    required_columns = [
        "timestamp",
        "predicted_anomaly",
        "anomaly_score"
    ]

    for column in required_columns:

        if column not in data.columns:
            return pd.DataFrame()

    data["timestamp"] = pd.to_datetime(
        data["timestamp"],
        errors="coerce"
    )

    data["predicted_anomaly"] = pd.to_numeric(
        data["predicted_anomaly"],
        errors="coerce"
    )

    data["anomaly_score"] = pd.to_numeric(
        data["anomaly_score"],
        errors="coerce"
    )

    data = data.dropna(
        subset=required_columns
    ).copy()

    data["predicted_anomaly"] = (
        data["predicted_anomaly"].astype(int)
    )

    data["_minute"] = (
        data["timestamp"].dt.floor("min")
    )

    return data


@st.cache_data
def load_incidents():

    if not INCIDENTS_PATH.exists():
        return []

    with open(
        INCIDENTS_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        incidents = json.load(file)

    if isinstance(incidents, dict):
        incidents = incidents.get("incidents", [])

    if not isinstance(incidents, list):
        return []

    return incidents


# ==================================================
# 4. HELPER FUNCTIONS
# ==================================================

def find_column(data, candidates):

    if data.empty:
        return None

    normalized_columns = {
        str(column).strip().lower(): column
        for column in data.columns
    }

    for candidate in candidates:

        if candidate.lower() in normalized_columns:
            return normalized_columns[candidate.lower()]

    return None


def safe_numeric(data, column):

    if not column:
        return pd.Series(dtype="float64")

    return pd.to_numeric(
        data[column],
        errors="coerce"
    )


# ==================================================
# 5. LOAD PROJECT DATA
# ==================================================

logs = load_logs()

ml_predictions = load_ml_predictions()

predicted_anomalies = pd.DataFrame()

if not ml_predictions.empty:

    predicted_anomalies = ml_predictions[
        ml_predictions["predicted_anomaly"] == 1
    ].copy()


# Identify log columns

timestamp_col = find_column(
    logs,
    ["timestamp", "time", "datetime", "date"]
)

status_col = find_column(
    logs,
    [
        "status_code",
        "status",
        "http_status",
        "response_status",
        "statuscode"
    ]
)

response_col = find_column(
    logs,
    [
        "response_time",
        "response_time_ms",
        "latency",
        "duration",
        "response_time_seconds"
    ]
)

endpoint_col = find_column(
    logs,
    [
        "endpoint",
        "path",
        "url",
        "request_path",
        "route"
    ]
)

method_col = find_column(
    logs,
    [
        "method",
        "http_method",
        "request_method"
    ]
)

ip_col = find_column(
    logs,
    [
        "source_ip",
        "ip",
        "ip_address",
        "client_ip",
        "remote_addr"
    ]
)


# ==================================================
# 6. CUSTOM DASHBOARD STYLING
# ==================================================

st.markdown(
    """
    <style>

    .stApp {
        background-color: #080f1e;
        color: #ffffff;
    }

    [data-testid="stSidebar"] {
        background-color: #111d35;
    }

    [data-testid="stSidebar"] * {
        color: #ffffff;
    }

    .main-title {
        font-size: 36px;
        font-weight: 800;
        color: #ffffff;
        margin-bottom: 5px;
    }

    .subtitle {
        color: #9fb3d1;
        font-size: 15px;
        margin-bottom: 25px;
    }

    .welcome-card {
        background: linear-gradient(
            120deg,
            #102c50,
            #07529a
        );
        padding: 28px;
        border-radius: 15px;
        margin-bottom: 25px;
        border: 1px solid #29466d;
    }

    .welcome-card h2 {
        color: white;
        margin-bottom: 10px;
    }

    .welcome-card p {
        color: #d4e5ff;
        font-size: 15px;
    }

    div[data-testid="stMetric"] {
        background: linear-gradient(
            135deg,
            #142746,
            #0c1930
        );
        border: 1px solid #29466d;
        padding: 18px;
        border-radius: 12px;
    }

    div[data-testid="stMetricLabel"] {
        color: #a9c4e8;
    }

    div[data-testid="stMetricValue"] {
        color: #ffffff;
    }

    h1, h2, h3 {
        color: #ffffff;
    }

    .stDataFrame {
        border: 1px solid #29466d;
        border-radius: 10px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ==================================================
# 7. SIDEBAR NAVIGATION
# ==================================================

st.sidebar.markdown(
    """
    <h1 style="color:#ffffff;">🛡️ WebGuard AI</h1>
    <p style="color:#9fb3d1;">
        Intelligent Website Monitoring
    </p>
    """,
    unsafe_allow_html=True
)

st.sidebar.divider()

section = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Live Logs",
        "Anomaly Detection",
        "AI Root Cause Analysis",
        "Incident History"
    ],
    key="main_navigation"
)

st.sidebar.divider()

st.sidebar.caption(
    "ML-Powered Website Anomaly Detection"
)

st.sidebar.caption(
    "AI-Assisted Root Cause Analysis"
)


# ==================================================
# 8. OVERVIEW
# ==================================================

if section == "Overview":

    st.markdown(
        '<div class="main-title">Dashboard Overview</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Monitor website activity, performance and anomalies.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="welcome-card">
            <h2>Welcome to WebGuard AI 🛡️</h2>
            <p>
                An intelligent website monitoring platform that
                combines Machine Learning anomaly detection with
                Large Language Model-based root cause analysis.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    if logs.empty:

        st.warning(
            "Website log data is unavailable. "
            "Check data/parsed_logs.csv."
        )

    else:

        total_requests = len(logs)

        if status_col:

            status_values = safe_numeric(
                logs,
                status_col
            )

            server_errors = int(
                (status_values >= 500).sum()
            )

        else:

            server_errors = 0

        if response_col:

            response_values = safe_numeric(
                logs,
                response_col
            ).dropna()

            average_response = (
                float(response_values.mean())
                if not response_values.empty
                else 0
            )

        else:

            average_response = 0

        detected_anomalies = len(
            predicted_anomalies
        )

        col1, col2, col3, col4 = st.columns(4)

        with col1:

            st.metric(
                "Total Requests",
                f"{total_requests:,}"
            )

        with col2:

            st.metric(
                "HTTP 5xx Errors",
                f"{server_errors:,}"
            )

        with col3:

            st.metric(
                "Average Response Time",
                f"{average_response:.4f}"
            )

        with col4:

            st.metric(
                "Detected Anomalies",
                f"{detected_anomalies:,}"
            )

        st.divider()

        # Traffic overview

        st.subheader("📈 Website Traffic Overview")

        if "_minute" in logs.columns:

            traffic = (
                logs.groupby("_minute")
                .size()
                .rename("Requests")
            )

            if not traffic.empty:

                st.line_chart(
                    traffic,
                    use_container_width=True
                )

            else:

                st.info(
                    "Traffic data is unavailable."
                )

        # Recent activity

        st.subheader("🕒 Recent Website Activity")

        st.dataframe(
            logs.tail(10).iloc[::-1],
            use_container_width=True
        )

    if ml_predictions.empty:

        st.info(
            "ML prediction file is unavailable. "
            "Check data/final_ml_predictions.csv."
        )


# ==================================================
# 9. LIVE LOGS
# ==================================================

elif section == "Live Logs":

    st.title("📋 Live Website Logs")

    st.write(
        "Explore the parsed website request logs."
    )

    if logs.empty:

        st.warning(
            "No website logs are available."
        )

    else:

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Total Log Records",
                len(logs)
            )

        with col2:

            if endpoint_col:

                unique_endpoints = (
                    logs[endpoint_col]
                    .nunique()
                )

            else:

                unique_endpoints = 0

            st.metric(
                "Unique Endpoints",
                unique_endpoints
            )

        st.divider()

        # Endpoint filtering

        if endpoint_col:

            endpoint_options = sorted(
                logs[endpoint_col]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            selected_endpoint = st.selectbox(
                "Filter by Endpoint",
                ["All Endpoints"] + endpoint_options
            )

            if selected_endpoint != "All Endpoints":

                filtered_logs = logs[
                    logs[endpoint_col].astype(str)
                    == selected_endpoint
                ]

            else:

                filtered_logs = logs.copy()

        else:

            filtered_logs = logs.copy()

        st.subheader("Website Request Records")

        st.write(
            f"Showing {min(len(filtered_logs), 100)} "
            f"of {len(filtered_logs)} records."
        )

        st.dataframe(
            filtered_logs.tail(100).iloc[::-1],
            use_container_width=True
        )


# ==================================================
# 10. ANOMALY DETECTION
# ==================================================

elif section == "Anomaly Detection":

    st.title("🚨 ML-Based Anomaly Detection")

    st.write(
        "Anomalies detected by the trained Isolation Forest model."
    )

    if ml_predictions.empty:

        st.warning(
            "ML prediction data is unavailable. "
            "Check data/final_ml_predictions.csv."
        )

    else:

        total_predictions = len(ml_predictions)

        total_anomalies = len(
            predicted_anomalies
        )

        normal_predictions = (
            total_predictions - total_anomalies
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Total Predictions",
                total_predictions
            )

        with col2:

            st.metric(
                "Detected Anomalies",
                total_anomalies
            )

        with col3:

            st.metric(
                "Normal Predictions",
                normal_predictions
            )

        st.divider()

        st.subheader("ML Prediction Results")

        st.dataframe(
            ml_predictions,
            use_container_width=True
        )

        st.subheader("🚨 Detected Anomalies")

        if predicted_anomalies.empty:

            st.success(
                "The ML model did not detect any anomalies."
            )

        else:

            anomaly_display = predicted_anomalies[
                [
                    "timestamp",
                    "predicted_anomaly",
                    "anomaly_score"
                ]
            ].copy()

            anomaly_display = anomaly_display.sort_values(
                "timestamp",
                ascending=False
            )

            st.dataframe(
                anomaly_display,
                use_container_width=True
            )

            st.info(
                "A higher anomaly score represents a stronger "
                "anomaly signal under this model's scoring convention."
            )


# ==================================================
# 11. AI ROOT CAUSE ANALYSIS
# ==================================================

elif section == "AI Root Cause Analysis":

    st.title("🤖 AI Root Cause Analysis")

    st.write(
        "Investigate ML-detected website anomalies using "
        "log evidence and AI-powered analysis."
    )

    if ml_predictions.empty:

        st.warning(
            "ML prediction data is unavailable. "
            "Check data/final_ml_predictions.csv."
        )

    elif predicted_anomalies.empty:

        st.success(
            "No anomalies were detected by the ML model."
        )

    else:

        st.subheader("Select an Anomaly")

        selected_prediction = st.selectbox(
            "Choose an anomaly to investigate",

            predicted_anomalies.to_dict("records"),

            format_func=lambda row: (
                f"{row['timestamp']} | "
                f"Anomaly Score: "
                f"{row['anomaly_score']:.4f}"
            )
        )

        selected_minute = pd.to_datetime(
            selected_prediction["timestamp"]
        ).floor("min")

        if "_minute" in logs.columns:

            matching_logs = logs[
                logs["_minute"] == selected_minute
            ].copy()

        else:

            matching_logs = pd.DataFrame()

        # ------------------------------------------
        # DISPLAY SELECTED ANOMALY
        # ------------------------------------------

        st.divider()

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Predicted Anomaly",
                int(
                    selected_prediction["predicted_anomaly"]
                )
            )

        with col2:

            st.metric(
                "Anomaly Score",
                f"{selected_prediction['anomaly_score']:.4f}"
            )

        with col3:

            st.metric(
                "Matching Requests",
                len(matching_logs)
            )

        st.info(
            "The anomaly score measures the strength of the "
            "ML anomaly signal. It is not the probability "
            "of a particular root cause."
        )

        # ------------------------------------------
        # MATCHING WEBSITE LOGS
        # ------------------------------------------

        st.subheader("📋 Corresponding Website Logs")

        if matching_logs.empty:

            st.warning(
                "No parsed logs match this anomaly window."
            )

        else:

            st.dataframe(
                matching_logs,
                use_container_width=True
            )

        # ------------------------------------------
        # BUILD ANOMALY EVIDENCE
        # ------------------------------------------

        anomaly = {

            "timestamp": str(
                selected_prediction["timestamp"]
            ),

            "predicted_anomaly": int(
                selected_prediction["predicted_anomaly"]
            ),

            "anomaly_score": float(
                selected_prediction["anomaly_score"]
            ),

            "request_count": int(
                len(matching_logs)
            )
        }

        if not matching_logs.empty:

            # --------------------------------------
            # HTTP STATUS ANALYSIS
            # --------------------------------------

            if status_col:

                status_values = safe_numeric(
                    matching_logs,
                    status_col
                )

                status_counts = (
                    status_values
                    .dropna()
                    .value_counts()
                    .to_dict()
                )

                anomaly["status_distribution"] = {

                    str(int(key)): int(value)

                    for key, value in status_counts.items()
                }

                # Isolate actual HTTP 5xx requests

                server_error_logs = matching_logs.loc[
                    status_values >= 500
                ].copy()

                anomaly["http_5xx_count"] = int(
                    len(server_error_logs)
                )

                # ----------------------------------
                # ENDPOINT ANALYSIS
                # ----------------------------------

                if endpoint_col:

                    anomaly["endpoints"] = (
                        matching_logs[endpoint_col]
                        .dropna()
                        .astype(str)
                        .unique()
                        .tolist()
                    )

                    anomaly["http_5xx_endpoints"] = (
                        server_error_logs[endpoint_col]
                        .dropna()
                        .astype(str)
                        .unique()
                        .tolist()
                    )

                # ----------------------------------
                # HTTP METHOD ANALYSIS
                # ----------------------------------

                if method_col:

                    anomaly["methods"] = (
                        matching_logs[method_col]
                        .dropna()
                        .astype(str)
                        .unique()
                        .tolist()
                    )

                    anomaly["http_5xx_methods"] = (
                        server_error_logs[method_col]
                        .dropna()
                        .astype(str)
                        .unique()
                        .tolist()
                    )

                # ----------------------------------
                # SOURCE IP ANALYSIS
                # ----------------------------------

                if ip_col:

                    anomaly["source_ips"] = (
                        matching_logs[ip_col]
                        .dropna()
                        .astype(str)
                        .unique()
                        .tolist()
                    )

                    anomaly["http_5xx_source_ips"] = (
                        server_error_logs[ip_col]
                        .dropna()
                        .astype(str)
                        .unique()
                        .tolist()
                    )

            # --------------------------------------
            # RESPONSE TIME ANALYSIS
            # --------------------------------------

            if response_col:

                valid_responses = safe_numeric(
                    matching_logs,
                    response_col
                ).dropna()

                anomaly["average_response_time"] = (

                    float(valid_responses.mean())

                    if not valid_responses.empty

                    else None
                )

                anomaly["maximum_response_time"] = (

                    float(valid_responses.max())

                    if not valid_responses.empty

                    else None
                )

        # ------------------------------------------
        # AI ROOT CAUSE ANALYSIS
        # ------------------------------------------

        st.divider()

        st.subheader("🧠 AI Investigation")

        try:

            incidents = load_incidents()

            with st.spinner(
                "Llama 3.2 is analyzing the selected anomaly..."
            ):

                result = analyze_root_cause(
                    anomaly,
                    incidents
                )

            st.success(
                "AI analysis completed."
            )

            st.subheader("🎯 Probable Root Cause")

            st.write(
                result["probable_root_cause"]
            )

            st.subheader("📖 Explanation")

            st.write(
                result["explanation"]
            )

            st.subheader("🔎 Supporting Evidence")

            for item in result["supporting_evidence"]:

                st.write(f"• {item}")

            st.subheader("🛠️ Recommended Actions")

            for item in result["recommended_actions"]:

                st.write(f"• {item}")

        except json.JSONDecodeError as exc:

            st.error(
                f"Incident history is not valid JSON: {exc}"
            )

        except Exception as exc:

            st.error(
                f"Analysis failed: {exc}"
            )


# ==================================================
# 12. INCIDENT HISTORY
# ==================================================

elif section == "Incident History":

    st.title("🕒 Incident History")

    st.write(
        "Explore historical website incidents, their causes "
        "and previously implemented solutions."
    )

    try:

        incidents = load_incidents()

        if not incidents:

            st.info(
                "No historical incidents are available."
            )

        else:

            st.write(
                f"Loaded **{len(incidents)}** "
                f"sample historical incidents."
            )

            st.divider()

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
                        incident.get(
                            "cause",
                            "Not specified"
                        )
                    )

                    st.write(
                        "**Solution:**",
                        incident.get(
                            "solution",
                            "Not specified"
                        )
                    )

    except Exception as exc:

        st.error(
            f"Could not load incident history: {exc}"
        )

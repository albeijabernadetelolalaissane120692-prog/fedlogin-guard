
from pathlib import Path
from datetime import datetime
import json

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
API_URL = "http://127.0.0.1:8000"
REPORT = ROOT / "results" / "deployment_url_model" / "report.json"

st.set_page_config(
    page_title="FedLogin-Guard",
    page_icon="🛡️",
    layout="wide"
)

if "scan_history" not in st.session_state:
    st.session_state.scan_history = []

st.title("🛡️ FedLogin-Guard")
st.caption(
    "AI-powered phishing risk intelligence "
    "for federated login security"
)

# API connection status
try:
    health = requests.get(f"{API_URL}/health", timeout=3)
    api_online = health.ok
except requests.RequestException:
    api_online = False

if api_online:
    st.sidebar.success("API Connected")
else:
    st.sidebar.error("API Disconnected")

st.sidebar.caption("FedLogin-Guard | URL-only Transformer")

scanner, dashboard, monitoring = st.tabs([
    "🔍 URL Scanner",
    "📊 Model Dashboard",
    "🛡️ Security Monitoring"
])

# ---------------- URL SCANNER ----------------

with scanner:
    st.subheader("Analyse a website URL")

    url = st.text_input(
        "Website URL",
        placeholder="https://example.com"
    )

    if st.button("Analyse URL", type="primary"):
        if not url.strip():
            st.warning("Please enter a URL.")

        else:
            try:
                response = requests.post(
                    f"{API_URL}/predict",
                    json={"url": url.strip()},
                    timeout=30
                )

                if response.ok:
                    result = response.json()

                    st.session_state.scan_history.append({
                        "Time": datetime.now().strftime(
                            "%Y-%m-%d %H:%M:%S"
                        ),
                        "URL": result["url"],
                        "Prediction": result["prediction"].upper(),
                        "Phishing Probability":
                            result["phishing_probability"],
                        "Risk Level": result["risk_level"]
                    })

                    st.subheader("Analysis Result")

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Prediction",
                        result["prediction"].upper()
                    )

                    col2.metric(
                        "Phishing Probability",
                        f'{result["phishing_probability"]:.2%}'
                    )

                    col3.metric(
                        "Risk Level",
                        result["risk_level"]
                    )

                    st.progress(
                        max(0.0, min(
                            1.0,
                            result["phishing_probability"]
                        ))
                    )

                    st.info(result["disclaimer"])

                    with st.expander("View complete analysis"):
                        st.json(result)

                else:
                    st.error(response.text)

            except requests.RequestException:
                st.error(
                    "Cannot connect to API. "
                    "Start FastAPI on port 8000."
                )

# ---------------- MODEL DASHBOARD ----------------

with dashboard:
    st.subheader("Model Performance")

    if not REPORT.exists():
        st.warning("Model report not found.")

    else:
        with REPORT.open(encoding="utf-8") as file:
            saved = json.load(file)

        report = saved.get("report", {})

        st.caption(
            "Saved URL-only Transformer experiment results"
        )

        col1, col2 = st.columns(2)

        roc_auc = report.get("test_roc_auc")
        pr_auc = report.get("test_pr_auc")

        if isinstance(roc_auc, (int, float)):
            col1.metric("Test ROC-AUC", f"{roc_auc:.4f}")

        if isinstance(pr_auc, (int, float)):
            col2.metric("Test PR-AUC", f"{pr_auc:.4f}")

        st.markdown("### Full Experiment Report")
        st.json(report)

        history = saved.get("history", [])

        if history:
            history_df = pd.DataFrame(history)

            st.markdown("### Training History")

            if "train_loss" in history_df.columns:
                st.plotly_chart(
                    px.line(
                        history_df,
                        x="epoch",
                        y="train_loss",
                        title="Training Loss",
                        markers=True
                    ),
                    use_container_width=True
                )

            if "val_auc" in history_df.columns:
                st.plotly_chart(
                    px.line(
                        history_df,
                        x="epoch",
                        y="val_auc",
                        title="Validation ROC-AUC",
                        markers=True
                    ),
                    use_container_width=True
                )

        st.info(
            "Experimental metrics are not guaranteed "
            "real-world detection performance. "
            "The deployed model analyses URLs only."
        )

# ---------------- SECURITY MONITORING ----------------

with monitoring:
    st.subheader("Security Monitoring")

    records = st.session_state.scan_history

    total = len(records)

    phishing = sum(
        item["Prediction"] == "PHISHING"
        for item in records
    )

    legitimate = sum(
        item["Prediction"] == "LEGITIMATE"
        for item in records
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Total URLs Scanned", total)
    col2.metric("Phishing Detected", phishing)
    col3.metric("Legitimate URLs", legitimate)

    st.divider()

    if records:
        df = pd.DataFrame(records)

        st.markdown("### Risk Distribution")

        risk_counts = (
            df["Risk Level"]
            .value_counts()
            .rename_axis("Risk Level")
            .reset_index(name="Count")
        )

        st.plotly_chart(
            px.pie(
                risk_counts,
                names="Risk Level",
                values="Count",
                title="Scanned URL Risk Distribution",
                hole=0.45
            ),
            use_container_width=True
        )

        st.markdown("### Recent URL Scans")

        st.dataframe(
            df.iloc[::-1],
            use_container_width=True,
            hide_index=True
        )

        csv = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Scan History (CSV)",
            data=csv,
            file_name="fedlogin_guard_scan_history.csv",
            mime="text/csv"
        )

    else:
        st.info(
            "No URLs scanned in this session yet. "
            "Visit the URL Scanner to begin."
        )

st.divider()

st.caption(
    "FedLogin-Guard | Research Prototype | "
    "URL-only Transformer"
)


import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from io import BytesIO

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)
# ==========================================
# 1. APP CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AmpereAI",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ AmpereAI")
st.subheader("AI-Powered Industrial Energy Optimization")

st.caption(
    "DEMO VERSION — All displayed energy data is simulated. "
    "No real factory or sensor is connected."
)

# ==========================================
# 2. SIMULATED INDUSTRIAL DATA
# ==========================================

@st.cache_data
def generate_data():

    np.random.seed(42)

    dates = pd.date_range(
        end=pd.Timestamp.now().floor("h"),
        periods=24 * 14,
        freq="h"
    )

    machines = {
        "Electric Motor": 35,
        "Air Compressor": 50,
        "Cooling System": 25,
        "Production Line": 65
    }

    records = []

    for machine, base in machines.items():

        for date in dates:

            hour = date.hour

            working_factor = (
                1.3 if 7 <= hour <= 18 else 0.75
            )

            consumption = (
                base * working_factor
                + np.random.normal(0, base * 0.07)
            )

            consumption = max(consumption, 1)

            records.append({
                "Date": date,
                "Machine": machine,
                "Consumption": consumption
            })

    df = pd.DataFrame(records)

    # Add simulated unusual consumption events
    anomaly_indices = np.random.choice(
        df.index,
        size=25,
        replace=False
    )

    df.loc[anomaly_indices, "Consumption"] *= 2.2

    return df


df = generate_data()

# ==========================================
# 3. AI ANOMALY DETECTION
# ==========================================

df["Hour"] = df["Date"].dt.hour

machine_codes = {
    name: number
    for number, name in enumerate(df["Machine"].unique())
}

df["Machine_Code"] = df["Machine"].map(machine_codes)

features = df[
    ["Consumption", "Hour", "Machine_Code"]
]

anomaly_model = IsolationForest(
    contamination=0.025,
    random_state=42
)

df["AI_Result"] = anomaly_model.fit_predict(features)

df["Anomaly"] = df["AI_Result"] == -1

# ==========================================
# 4. MACHINE SELECTION
# ==========================================

st.header("🔍 Industrial Machine Monitoring")

machine_options = (
    ["All Machines"]
    + sorted(df["Machine"].unique().tolist())
)

selected_machine = st.selectbox(
    "Select an industrial machine:",
    machine_options
)

if selected_machine == "All Machines":
    view_df = df.copy()
else:
    view_df = df[
        df["Machine"] == selected_machine
    ].copy()

st.info(f"Currently monitoring: {selected_machine}")

# ==========================================
# 5. MAIN DASHBOARD
# ==========================================

st.header("📊 Energy Monitoring Dashboard")

total_consumption = view_df["Consumption"].sum()

average_consumption = view_df["Consumption"].mean()

anomaly_count = int(view_df["Anomaly"].sum())

anomaly_rate = (
    anomaly_count / len(view_df) * 100
    if len(view_df) > 0 else 0
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Energy",
    f"{total_consumption:,.0f} kWh"
)

col2.metric(
    "Average Consumption",
    f"{average_consumption:.1f} kWh"
)

col3.metric(
    "Detected Anomalies",
    anomaly_count
)

col4.metric(
    "Anomaly Rate",
    f"{anomaly_rate:.1f}%"
)

st.caption("Metrics cover the simulated 14-day monitoring period.")

# ==========================================
# 6. ENERGY CONSUMPTION CHART
# ==========================================

st.header("📈 Energy Consumption Analysis")

hourly = (
    view_df.groupby("Date")["Consumption"]
    .sum()
    .reset_index()
)

fig = px.line(
    hourly,
    x="Date",
    y="Consumption",
    title=f"Energy Consumption — {selected_machine}",
    labels={
        "Date": "Date",
        "Consumption": "Energy (kWh)"
    }
)

st.plotly_chart(fig, width="stretch")

# ==========================================
# 7. MACHINE COMPARISON
# ==========================================

st.subheader("🏭 Consumption Comparison — All Machines")

machine_usage = (
    df.groupby("Machine")["Consumption"]
    .sum()
    .reset_index()
    .sort_values("Consumption", ascending=False)
)

fig2 = px.bar(
    machine_usage,
    x="Machine",
    y="Consumption",
    color="Machine",
    title="Total Energy Consumption by Machine"
)

st.plotly_chart(fig2, width="stretch")

# ==========================================
# 8. AI ANOMALY DETECTION RESULTS
# ==========================================

st.header("🚨 AI Anomaly Detection")

anomalies = view_df[
    view_df["Anomaly"]
].copy()

if not anomalies.empty:

    st.warning(
        f"The AI detected {len(anomalies)} unusual "
        "consumption records."
    )

    st.dataframe(
        anomalies[
            ["Date", "Machine", "Consumption"]
        ].sort_values("Date", ascending=False),
        width="stretch"
    )

else:

    st.success("No unusual consumption detected.")

# ==========================================
# 9. 24-HOUR ENERGY FORECAST
# ==========================================

st.header("🔮 Energy Forecast — Next 24 Hours")

forecast_data = (
    hourly.copy()
    .set_index("Date")
    .asfreq("h")
)

forecast_data["Hour"] = forecast_data.index.hour
forecast_data["Day"] = forecast_data.index.dayofweek

forecast_data["Lag_1"] = (
    forecast_data["Consumption"].shift(1)
)

forecast_data["Lag_24"] = (
    forecast_data["Consumption"].shift(24)
)

forecast_data["Rolling_24"] = (
    forecast_data["Consumption"]
    .shift(1)
    .rolling(24)
    .mean()
)

training = forecast_data.dropna()

if len(training) >= 24:

    X = training[
        ["Hour", "Day", "Lag_1", "Lag_24", "Rolling_24"]
    ]

    y = training["Consumption"]

    forecast_model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    forecast_model.fit(X, y)

    future_values = list(
        forecast_data["Consumption"].values
    )

    future_dates = pd.date_range(
        start=hourly["Date"].max() + pd.Timedelta(hours=1),
        periods=24,
        freq="h"
    )

    predictions = []

    for future_date in future_dates:

        lag_1 = future_values[-1]
        lag_24 = future_values[-24]

        rolling_24 = np.mean(
            future_values[-24:]
        )

        input_data = pd.DataFrame([{
            "Hour": future_date.hour,
            "Day": future_date.dayofweek,
            "Lag_1": lag_1,
            "Lag_24": lag_24,
            "Rolling_24": rolling_24
        }])

        prediction = forecast_model.predict(
            input_data
        )[0]

        predictions.append(max(prediction, 0))

        future_values.append(max(prediction, 0))

    forecast_df = pd.DataFrame({
        "Date": future_dates,
        "Predicted Consumption": predictions
    })

    fig3 = px.line(
        forecast_df,
        x="Date",
        y="Predicted Consumption",
        title="Predicted Energy Consumption — Next 24 Hours"
    )

    st.plotly_chart(fig3, width="stretch")

    st.metric(
        "Predicted Total Energy — Next 24 Hours",
        f"{sum(predictions):,.1f} kWh"
    )

else:

    st.warning(
        "Not enough historical data to generate a forecast."
    )

# ==========================================
# 10. ENERGY COST & SAVINGS ESTIMATOR
# ==========================================

st.header("💰 Energy Cost & Savings Estimator")

electricity_price = st.number_input(
    "Electricity price (MAD per kWh)",
    min_value=0.1,
    max_value=20.0,
    value=1.20,
    step=0.10
)

total_cost = (
    total_consumption * electricity_price
)

cost_col1, cost_col2 = st.columns(2)

cost_col1.metric(
    "Estimated Energy Cost",
    f"{total_cost:,.2f} MAD"
)

cost_col2.metric(
    "Electricity Price",
    f"{electricity_price:.2f} MAD/kWh"
)

machine_cost = (
    df.groupby("Machine")["Consumption"]
    .sum()
    .reset_index()
)

machine_cost["Estimated Cost (MAD)"] = (
    machine_cost["Consumption"] * electricity_price
)

fig_cost = px.bar(
    machine_cost,
    x="Machine",
    y="Estimated Cost (MAD)",
    color="Machine",
    title="Estimated Electricity Cost by Machine"
)

st.plotly_chart(fig_cost, width="stretch")

savings_rate = st.slider(
    "Hypothetical energy reduction (%)",
    min_value=1,
    max_value=30,
    value=10
)

potential_savings = (
    total_cost * savings_rate / 100
)

st.metric(
    "Potential Savings Scenario",
    f"{potential_savings:,.2f} MAD"
)

st.caption(
    "Cost and savings are estimates based on simulated "
    "energy consumption and the price entered."
)

# ==========================================
# 11. SMART ALERTS CENTER
# ==========================================

st.header("🚨 Smart Alerts Center")

if not anomalies.empty:

    alerts = anomalies.copy()

    machine_baselines = (
        df.groupby("Machine")["Consumption"]
        .median()
    )

    alerts["Baseline"] = (
        alerts["Machine"].map(machine_baselines)
    )

    alerts["Severity"] = np.where(
        alerts["Consumption"] > alerts["Baseline"] * 1.8,
        "Critical",
        "Warning"
    )

    alerts = alerts.sort_values(
        "Date",
        ascending=False
    )

    critical_count = int(
        (alerts["Severity"] == "Critical").sum()
    )

    warning_count = int(
        (alerts["Severity"] == "Warning").sum()
    )

    alert_col1, alert_col2 = st.columns(2)

    alert_col1.metric(
        "Critical Alerts",
        critical_count
    )

    alert_col2.metric(
        "Warning Alerts",
        warning_count
    )

    st.dataframe(
        alerts[
            ["Date", "Machine", "Consumption", "Severity"]
        ],
        width="stretch"
    )

else:

    st.success("No active anomaly alerts detected.")

st.caption(
    "Severity is a simulated-data indicator, not a confirmed "
    "equipment fault or safety alarm."
)

# ==========================================
# 12. ADVANCED ENERGY RECOMMENDATIONS
# ==========================================

st.header("💡 Advanced AI Energy Recommendations")

recommendations = []

for machine_name, machine_data in view_df.groupby("Machine"):

    average = machine_data["Consumption"].mean()

    machine_anomalies = int(
        machine_data["Anomaly"].sum()
    )

    machine_anomaly_rate = (
        machine_anomalies / len(machine_data) * 100
    )

    baseline = df[
        df["Machine"] == machine_name
    ]["Consumption"].median()

    working_hours = machine_data[
        machine_data["Hour"].between(7, 18)
    ]

    non_working_hours = machine_data[
        ~machine_data["Hour"].between(7, 18)
    ]

    if not working_hours.empty and not non_working_hours.empty:

        working_average = (
            working_hours["Consumption"].mean()
        )

        non_working_average = (
            non_working_hours["Consumption"].mean()
        )

    else:

        working_average = 0
        non_working_average = 0

    if machine_anomalies >= 3:

        priority = "HIGH"

        advice = (
            "Investigate unusual consumption records. "
            "Check operating conditions and maintenance status."
        )

    elif average > baseline * 1.10:

        priority = "MEDIUM"

        advice = (
            "Review operating schedules and inspect "
            "possible sources of excessive energy consumption."
        )

    elif (
        working_average > 0
        and non_working_average > working_average * 0.9
    ):

        priority = "MEDIUM"

        advice = (
            "Review energy consumption outside working hours. "
            "Check whether equipment needs to remain operating."
        )

    else:

        priority = "LOW"

        advice = (
            "Continue monitoring and maintain regular "
            "energy-efficiency inspections."
        )

    recommendations.append({
        "Machine": machine_name,
        "Average Consumption (kWh)": round(average, 2),
        "Anomaly Rate (%)": round(machine_anomaly_rate, 2),
        "Priority": priority,
        "Recommendation": advice
    })

recommendations_df = pd.DataFrame(
    recommendations
)

if not recommendations_df.empty:

    st.dataframe(
        recommendations_df,
        width="stretch"
    )

    high_priority = recommendations_df[
        recommendations_df["Priority"] == "HIGH"
    ]

    if not high_priority.empty:

        st.warning(
            f"{len(high_priority)} machine(s) require "
            "priority investigation."
        )

    else:

        st.success(
            "No machines currently meet the high-priority "
            "investigation criteria."
        )

st.caption(
    "Recommendations use simple analytical rules based on "
    "simulated data. They require validation in a real factory."
)

# ==========================================
# 13. PDF ENERGY REPORT GENERATOR
# ==========================================

st.header("📄 Download Energy Report")

def generate_pdf_report():

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=landscape(A4),
        rightMargin=1.5 * cm,
        leftMargin=1.5 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm
    )

    styles = getSampleStyleSheet()

    story = []

    story.append(
        Paragraph("AmpereAI - Industrial Energy Report", styles["Title"])
    )

    story.append(Spacer(1, 12))

    story.append(
        Paragraph(
            "AI-Powered Industrial Energy Optimization",
            styles["Heading2"]
        )
    )

    story.append(Spacer(1, 10))

    story.append(
        Paragraph(
            f"Report date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}",
            styles["Normal"]
        )
    )

    story.append(
        Paragraph(
            f"Monitoring scope: {selected_machine}",
            styles["Normal"]
        )
    )

    story.append(Spacer(1, 15))

    # Energy summary
    story.append(
        Paragraph("1. Energy Consumption Summary", styles["Heading2"])
    )

    summary_data = [
        ["Indicator", "Value"],
        ["Total Energy Consumption", f"{total_consumption:,.2f} kWh"],
        ["Average Consumption", f"{average_consumption:.2f} kWh"],
        ["Detected Anomalies", str(anomaly_count)],
        ["Estimated Energy Cost", f"{total_cost:,.2f} MAD"],
        ["Hypothetical Savings", f"{potential_savings:,.2f} MAD"]
    ]

    summary_table = Table(
        summary_data,
        colWidths=[9 * cm, 7 * cm]
    )

    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#163A5F")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 8),
        ("BACKGROUND", (0, 1), (-1, -1), colors.whitesmoke)
    ]))

    story.append(summary_table)
    story.append(Spacer(1, 18))

    # Forecast
    story.append(
        Paragraph("2. Energy Forecast", styles["Heading2"])
    )

    if "forecast_df" in locals() or "forecast_df" in globals():

        forecast_total = forecast_df[
            "Predicted Consumption"
        ].sum()

        forecast_data = [
            ["Forecast Period", "Predicted Energy"],
            ["Next 24 Hours", f"{forecast_total:,.2f} kWh"]
        ]

    else:

        forecast_data = [
            ["Forecast", "Status"],
            ["Next 24 Hours", "Not available"]
        ]

    forecast_table = Table(forecast_data)

    forecast_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#163A5F")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 8)
    ]))

    story.append(forecast_table)
    story.append(Spacer(1, 18))

    # Recommendations
    story.append(
        Paragraph("3. Machine Recommendations", styles["Heading2"])
    )

    recommendation_data = [
        ["Machine", "Average kWh", "Priority", "Recommendation"]
    ]

    for _, row in recommendations_df.iterrows():

        recommendation_data.append([
            str(row["Machine"]),
            str(row["Average Consumption (kWh)"]),
            str(row["Priority"]),
            Paragraph(
                str(row["Recommendation"]),
                styles["BodyText"]
            )
        ])

    recommendation_table = Table(
        recommendation_data,
        colWidths=[4 * cm, 3 * cm, 2.5 * cm, 14 * cm],
        repeatRows=1
    )

    recommendation_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#163A5F")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("PADDING", (0, 0), (-1, -1), 7)
    ]))

    story.append(recommendation_table)
    story.append(Spacer(1, 18))

    # Anomaly summary
    story.append(
        Paragraph("4. Detected Anomalies", styles["Heading2"])
    )

    anomaly_data = [
        ["Date", "Machine", "Consumption (kWh)"]
    ]

    for _, row in anomalies.head(10).iterrows():

        anomaly_data.append([
            str(row["Date"]),
            str(row["Machine"]),
            f"{row['Consumption']:.2f}"
        ])

    if len(anomaly_data) == 1:
        anomaly_data.append(["No anomalies", "-", "-"])

    anomaly_table = Table(
        anomaly_data,
        colWidths=[7 * cm, 6 * cm, 5 * cm],
        repeatRows=1
    )

    anomaly_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#163A5F")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 7)
    ]))

    story.append(anomaly_table)
    story.append(Spacer(1, 20))

    # Disclaimer
    story.append(
        Paragraph(
            "IMPORTANT: This report is generated from simulated "
            "energy data. Predictions, anomaly alerts, costs and "
            "potential savings are estimates only. They are not "
            "verified industrial results or confirmed equipment faults.",
            styles["Italic"]
        )
    )

    document.build(story)

    buffer.seek(0)

    return buffer.getvalue()


pdf_file = generate_pdf_report()

st.download_button(
    label="📥 Download AmpereAI Energy Report (PDF)",
    data=pdf_file,
    file_name="AmpereAI_Energy_Report.pdf",
    mime="application/pdf",
    width="stretch"
)

st.success("Your energy report is ready to download.")


# ==========================================
# 14. FOOTER
# ==========================================

st.divider()

st.markdown(
    "### ⚡ AmpereAI"
)

st.write(
    "Turning Energy Data into Smart Decisions."
)

st.caption(
    "Experimental prototype | Simulated data | "
    "Predictions and recommendations are not verified "
    "industrial results."
)

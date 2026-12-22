import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

st.set_page_config(page_title="AI Machine Breakdown Predictor", page_icon="⚙️", layout="wide")

st.title("⚙️ AI-Based Machine Breakdown Prediction")
st.caption("TECH TITANS | CSBS | KPR Institute of Engineering and Technology")
st.warning(
    "DEMO PROTOTYPE: This app uses synthetic sample data created for demonstration. "
    "Its risk estimates are not validated for real machines and must not guide real maintenance or safety decisions."
)

DATA_FILE = Path(__file__).parent / "sample_machine_data.csv"
FEATURES = [
    "machine_type", "operating_hours", "days_since_last_service",
    "past_breakdowns", "avg_temperature_c", "avg_vibration_mm_s",
    "avg_pressure_psi", "repair_duration_hours"
]
TARGET = "breakdown_within_7_days"
NUMERIC = [c for c in FEATURES if c != "machine_type"]
CATEGORICAL = ["machine_type"]

@st.cache_data
def load_data():
    return pd.read_csv(DATA_FILE)

@st.cache_resource
def train_model(data):
    X = data[FEATURES]
    y = data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    prep = ColumnTransformer([
        ("num", numeric_pipe, NUMERIC),
        ("cat", categorical_pipe, CATEGORICAL)
    ])
    model = Pipeline([
        ("prep", prep),
        ("rf", RandomForestClassifier(n_estimators=180, random_state=42, class_weight="balanced"))
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1-score": f1_score(y_test, pred, zero_division=0),
        "Confusion matrix": confusion_matrix(y_test, pred)
    }
    return model, metrics

data = load_data()
model, metrics = train_model(data)

st.subheader("Machine overview")
c1, c2, c3 = st.columns(3)
c1.metric("Sample machine records", f"{len(data):,}")
c2.metric("Machine types", data["machine_type"].nunique())
c3.metric("Demo model", "Random Forest")

left, right = st.columns([1.05, 1])
with left:
    st.subheader("Enter machine details")
    with st.form("prediction_form"):
        machine = st.selectbox("Machine type", sorted(data["machine_type"].unique()))
        hours = st.number_input("Total operating hours", min_value=0, max_value=100000, value=4200, step=100)
        service_days = st.number_input("Days since last service", min_value=0, max_value=1000, value=75)
        breakdowns = st.number_input("Past breakdown count", min_value=0, max_value=100, value=1)
        temp = st.number_input("Average temperature (°C)", min_value=0.0, max_value=200.0, value=75.0, step=0.5)
        vibration = st.number_input("Average vibration (mm/s)", min_value=0.0, max_value=30.0, value=3.8, step=0.1)
        pressure = st.number_input("Average pressure (psi)", min_value=0.0, max_value=500.0, value=112.0, step=1.0)
        repair = st.number_input("Average repair duration (hours)", min_value=0.0, max_value=500.0, value=7.0, step=0.5)
        submitted = st.form_submit_button("Predict breakdown risk", type="primary")

with right:
    st.subheader("Prediction result")
    if submitted:
        row = pd.DataFrame([{
            "machine_type": machine,
            "operating_hours": hours,
            "days_since_last_service": service_days,
            "past_breakdowns": breakdowns,
            "avg_temperature_c": temp,
            "avg_vibration_mm_s": vibration,
            "avg_pressure_psi": pressure,
            "repair_duration_hours": repair
        }])
        risk = float(model.predict_proba(row)[0][1])
        if risk < 0.30:
            level, advice = "LOW", "Continue routine monitoring and follow the scheduled service plan."
        elif risk < 0.65:
            level, advice = "MEDIUM", "Plan an inspection and review recent maintenance records."
        else:
            level, advice = "HIGH", "Prioritise a technician review before relying on this machine."
        st.metric("Estimated demo risk", f"{risk*100:.1f}%")
        st.progress(risk)
        st.markdown(f"### Risk category: {level}")
        st.info(advice)
        st.caption("This is a model-generated demonstration estimate, not a confirmed diagnosis or safety clearance.")
    else:
        st.info("Enter the machine details and select **Predict breakdown risk** to see a demonstration result.")

st.divider()
st.subheader("Sample dataset")
st.dataframe(data.head(12), use_container_width=True)
st.download_button(
    "Download sample CSV",
    data=data.to_csv(index=False).encode("utf-8"),
    file_name="sample_machine_data.csv",
    mime="text/csv"
)

st.subheader("Demo model evaluation")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Accuracy", f"{metrics['Accuracy']:.2%}")
m2.metric("Precision", f"{metrics['Precision']:.2%}")
m3.metric("Recall", f"{metrics['Recall']:.2%}")
m4.metric("F1-score", f"{metrics['F1-score']:.2%}")
st.caption("Metrics are measured on a held-out split of the synthetic dataset; they do not represent real-world performance.")
cm = pd.DataFrame(metrics["Confusion matrix"], index=["Actual no breakdown", "Actual breakdown"], columns=["Predicted no breakdown", "Predicted breakdown"])
st.write("Confusion matrix")
st.dataframe(cm, use_container_width=True)

st.subheader("How the prototype works")
st.markdown("""
1. Load the sample maintenance and operating records.
2. Prepare numeric and machine-category features.
3. Train a Random Forest classifier.
4. Test it on records held out from training.
5. Estimate the demonstration risk for the entered machine details.
6. Show an inspection suggestion for human review.
""")

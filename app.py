
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
import streamlit.components.v1 as components
from pathlib import Path

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="DisasterAI",
    page_icon="🌊",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "processed_flood_data.csv"
MODEL_PATH = BASE_DIR / "models" / "flood_type_model.pkl"
MAP_PATH = BASE_DIR / "reports" / "india_flood_map.html"
FIGURE_PATH = BASE_DIR / "reports" / "figures"

# ---------------- LOAD DATA ----------------

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

df = load_data()

# ---------------- SIDEBAR ----------------

st.sidebar.title("🌊 DisasterAI")
st.sidebar.write("Disaster Analysis Platform")

page = st.sidebar.selectbox(
    "Navigation",
    [
        "Overview",
        "Flood Prediction",
        "India Flood Map",
        "Model Evaluation",
        "About"
    ]
)

# ---------------- OVERVIEW ----------------

if page == "Overview":

    st.title("🌊 DisasterAI Dashboard")

    st.write(
        "An AI/ML educational platform for historical flood "
        "event analysis and classification."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Flood Events",
        len(df)
    )

    col2.metric(
        "Flood Types",
        df["Flood Type"].nunique()
    )

    col3.metric(
        "Average Duration",
        f"{df['Event Duration (days)'].mean():.2f} days"
    )

    st.divider()

    st.subheader("Flood Type Distribution")

    flood_counts = df["Flood Type"].value_counts().reset_index()
    flood_counts.columns = ["Flood Type", "Count"]

    fig = px.pie(
        flood_counts,
        names="Flood Type",
        values="Count",
        title="Distribution of Historical Flood Types"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Flood Event Duration")

    fig2 = px.histogram(
        df,
        x="Event Duration (days)",
        title="Historical Flood Event Duration"
    )

    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Peak Discharge Analysis")

    fig3 = px.histogram(
        df,
        x="Peak Discharge Q (cumec)",
        title="Peak Discharge Distribution"
    )

    st.plotly_chart(fig3, use_container_width=True)


# ---------------- FLOOD PREDICTION ----------------

elif page == "Flood Prediction":

    st.title("🔮 Flood Type Classification")

    st.write(
        "Enter historical event characteristics "
        "to classify the flood type."
    )

    model = load_model()

    features = [
        "Peak Flood Level (m)",
        "Num Peak FL",
        "Peak Discharge Q (cumec)",
        "Flood Volume (cumec)",
        "Event Duration (days)",
        "Time to Peak (days)",
        "Recession Time (day)",
        "Start Date_month",
        "Start Date_year"
    ]

    values = {}

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        for i, feature in enumerate(features):

            default_value = float(df[feature].median())

            with col1 if i % 2 == 0 else col2:

                values[feature] = st.number_input(
                    feature,
                    value=default_value
                )

        submitted = st.form_submit_button(
            "Predict Flood Type"
        )

    if submitted:

        input_df = pd.DataFrame(
            [values],
            columns=features
        )

        prediction = model.predict(input_df)[0]

        st.success(
            f"Predicted Flood Type: {prediction}"
        )

    st.warning(
        "Educational demonstration only. This model "
        "classifies historical event characteristics; "
        "it does not forecast future floods or provide "
        "emergency warnings."
    )


# ---------------- INDIA FLOOD MAP ----------------

elif page == "India Flood Map":

    st.title("🇮🇳 India Flood Monitoring Map")

    st.write(
        "Historical flood monitoring station locations across India."
    )

    if MAP_PATH.exists():

        with open(MAP_PATH, "r", encoding="utf-8") as file:
            map_html = file.read()

        components.html(
            map_html,
            height=650,
            scrolling=True
        )

    else:

        st.error("India flood map file not found.")


# ---------------- MODEL EVALUATION ----------------

elif page == "Model Evaluation":

    st.title("📊 Model Evaluation")

    st.write(
        "Visual evaluation of the Random Forest "
        "flood classification model."
    )

    confusion_path = FIGURE_PATH / "confusion_matrix.png"
    importance_path = FIGURE_PATH / "feature_importance.png"

    st.subheader("1. Confusion Matrix")

    if confusion_path.exists():

        st.image(
            str(confusion_path),
            use_container_width=True
        )

    else:

        st.warning(
            "Confusion matrix not found. "
            "Run python src/model_evaluation.py"
        )

    st.divider()

    st.subheader("2. Feature Importance")

    if importance_path.exists():

        st.image(
            str(importance_path),
            use_container_width=True
        )

    else:

        st.warning(
            "Feature importance graph not found. "
            "Run python src/model_evaluation.py"
        )

    st.info(
        "These graphs come from a separately trained evaluation "
        "model, not necessarily the model loaded on the "
        "Flood Prediction page."
    )


# ---------------- ABOUT ----------------

elif page == "About":

    st.title("About DisasterAI")

    st.write("""
    DisasterAI is an educational AI/ML project developed
    to analyze historical flood events in India.

    **Technologies Used:**
    - Python
    - Pandas and NumPy
    - Scikit-learn
    - Random Forest Classifier
    - Streamlit
    - Plotly
    - Folium
    - Matplotlib

    **Dataset:** INDOFLOODS

    **Main Features:**
    - Historical flood data analysis
    - Flood type classification
    - India flood monitoring station map
    - Model evaluation graphs
    """)

    st.warning(
        "Educational demonstration only. This model "
        "does not forecast future floods or provide "
        "emergency warnings."
    )

# ---------------- FOOTER ----------------

st.sidebar.divider()
st.sidebar.caption("DisasterAI | Educational AIML Project")


import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
import streamlit.components.v1 as components
from pathlib import Path

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="DisasterAI | Flood Analytics",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "processed_flood_data.csv"
MODEL_PATH = BASE_DIR / "models" / "flood_type_model.pkl"
MAP_PATH = BASE_DIR / "reports" / "india_flood_map.html"
FIGURE_PATH = BASE_DIR / "reports" / "figures"

# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>
.stApp {
    background-color: #f4f7fb;
}

[data-testid="stSidebar"] {
    background-color: #10243a;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #10243a;
}

.subtitle {
    color: #60758b;
    font-size: 15px;
}

.metric-card {
    background: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #e1e8f0;
    box-shadow: 0 3px 12px rgba(20, 45, 70, 0.05);
}

.metric-label {
    color: #60758b;
    font-size: 14px;
}

.metric-value {
    color: #10243a;
    font-size: 27px;
    font-weight: 800;
}

.section-title {
    color: #10243a;
    font-size: 22px;
    font-weight: 700;
}

div.stButton > button,
div.stFormSubmitButton > button {
    background-color: #087e8b;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 22px;
    font-weight: 600;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    background-color: #06636d;
    color: white;
}
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD DATA ----------------

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


try:
    df = load_data()
except Exception as e:
    st.error(f"Unable to load dataset: {e}")
    st.stop()


# ---------------- SIDEBAR ----------------

st.sidebar.markdown("# 🌊 DisasterAI")
st.sidebar.caption("INTELLIGENT FLOOD ANALYTICS")
st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Flood Prediction",
        "India Flood Map",
        "Model Evaluation",
        "About"
    ]
)

st.sidebar.divider()
st.sidebar.markdown("**Project Information**")
st.sidebar.caption("Dataset: INDOFLOODS")
st.sidebar.caption("Model: Random Forest")
st.sidebar.caption("Platform: Streamlit")

st.sidebar.divider()
st.sidebar.caption("Developed as an educational AIML project")


# ---------------- REUSABLE METRIC ----------------

def metric_card(label, value, icon):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{icon} {label}</div>
        <div class="metric-value">{value}</div>
    </div>
    """, unsafe_allow_html=True)


# ---------------- OVERVIEW ----------------

if page == "Overview":

    st.markdown(
        '<div class="main-title">🌊 DisasterAI Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Historical Flood Analysis and Classification Platform</div>',
        unsafe_allow_html=True
    )

    st.write("")

    # KPI CARDS

    col1, col2, col3, col4 = st.columns(4)

    col1.markdown(
        f'<div class="metric-card"><div class="metric-label">🌊 Total Flood Events</div><div class="metric-value">{len(df):,}</div></div>',
        unsafe_allow_html=True
    )

    col2.markdown(
        f'<div class="metric-card"><div class="metric-label">📊 Flood Types</div><div class="metric-value">{df["Flood Type"].nunique()}</div></div>',
        unsafe_allow_html=True
    )

    col3.markdown(
        f'<div class="metric-card"><div class="metric-label">⏱️ Average Duration</div><div class="metric-value">{df["Event Duration (days)"].mean():.1f} Days</div></div>',
        unsafe_allow_html=True
    )

    col4.markdown(
        f'<div class="metric-card"><div class="metric-label">📁 Dataset Records</div><div class="metric-value">{len(df):,}</div></div>',
        unsafe_allow_html=True
    )

    st.write("")
    st.divider()

    # FLOOD DISTRIBUTION

    st.markdown(
        '<div class="section-title">📊 Flood Type Distribution</div>',
        unsafe_allow_html=True
    )

    flood_counts = df["Flood Type"].value_counts().reset_index()
    flood_counts.columns = ["Flood Type", "Count"]

    col1, col2 = st.columns([1.2, 1])

    with col1:

        fig = px.pie(
            flood_counts,
            names="Flood Type",
            values="Count",
            hole=0.55,
            title="Historical Flood Types"
        )

        fig.update_layout(
            template="plotly_white",
            height=380
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        fig2 = px.bar(
            flood_counts,
            x="Flood Type",
            y="Count",
            color="Flood Type",
            title="Flood Event Count"
        )

        fig2.update_layout(
            template="plotly_white",
            height=380,
            showlegend=False
        )

        st.plotly_chart(fig2, use_container_width=True)

    st.divider()

    # DURATION AND DISCHARGE

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("⏱️ Flood Event Duration")

        fig3 = px.histogram(
            df,
            x="Event Duration (days)",
            nbins=25,
            title="Duration Distribution"
        )

        fig3.update_layout(template="plotly_white")
        st.plotly_chart(fig3, use_container_width=True)

    with col2:

        st.subheader("💧 Peak Discharge Analysis")

        fig4 = px.histogram(
            df,
            x="Peak Discharge Q (cumec)",
            nbins=25,
            title="Peak Discharge Distribution"
        )

        fig4.update_layout(template="plotly_white")
        st.plotly_chart(fig4, use_container_width=True)

    st.divider()

    st.subheader("📋 Historical Flood Data Preview")
    st.dataframe(df.head(10), use_container_width=True)

    st.info(
        "This dashboard analyzes historical flood events. "
        "It does not provide live flood forecasts or emergency warnings."
    )


# ---------------- FLOOD PREDICTION ----------------

elif page == "Flood Prediction":

    st.markdown(
        '<div class="main-title">🔮 Flood Type Classification</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Classify historical event characteristics using the trained Random Forest model.</div>',
        unsafe_allow_html=True
    )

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

    try:
        model = load_model()
    except Exception as e:
        st.error(f"Unable to load model: {e}")
        st.stop()

    st.write("")
    st.subheader("Enter Event Characteristics")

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
            "🔍 Classify Flood Type",
            use_container_width=True
        )

    if submitted:

        try:
            input_df = pd.DataFrame(
                [values],
                columns=features
            )

            prediction = model.predict(input_df)[0]

            st.success("Classification completed successfully!")

            st.markdown("### Prediction Result")

            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">CLASSIFIED FLOOD TYPE</div>
                    <div class="metric-value">🌊 {prediction}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        except Exception as e:
            st.error(f"Prediction failed: {e}")

    st.warning(
        "Educational demonstration only. This model classifies "
        "historical event characteristics; it does not forecast "
        "future floods or provide emergency warnings."
    )


# ---------------- INDIA FLOOD MAP ----------------

elif page == "India Flood Map":

    st.markdown(
        '<div class="main-title">🇮🇳 India Flood Monitoring Map</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Explore historical flood monitoring station locations.</div>',
        unsafe_allow_html=True
    )

    st.write("")

    if MAP_PATH.exists():

        with open(MAP_PATH, "r", encoding="utf-8") as file:
            map_html = file.read()

        components.html(
            map_html,
            height=700,
            scrolling=True
        )

    else:
        st.error("India flood map file not found.")

    st.caption(
        "Click a station marker to view its available location details."
    )


# ---------------- MODEL EVALUATION ----------------

elif page == "Model Evaluation":

    st.markdown(
        '<div class="main-title">📊 Model Evaluation</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Visual analysis of the Random Forest classification model.</div>',
        unsafe_allow_html=True
    )

    confusion_path = FIGURE_PATH / "confusion_matrix.png"
    importance_path = FIGURE_PATH / "feature_importance.png"

    st.write("")
    st.subheader("1. Confusion Matrix")

    if confusion_path.exists():
        st.image(
            str(confusion_path),
            use_container_width=True
        )
    else:
        st.warning(
            "Confusion matrix not found. Run python src/model_evaluation.py"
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
            "Feature importance graph not found. Run python src/model_evaluation.py"
        )

    st.info(
        "These graphs come from a separately trained evaluation model, "
        "not necessarily the model loaded on the Flood Prediction page."
    )


# ---------------- ABOUT ----------------

elif page == "About":

    st.markdown(
        '<div class="main-title">ℹ️ About DisasterAI</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Understanding the project, technology and workflow.</div>',
        unsafe_allow_html=True
    )

    st.write("")

    st.markdown("""
    ### 🌊 Project Introduction

    DisasterAI is an educational AI/ML platform designed to
    analyze historical flood events in India and classify
    flood types using machine learning.

    ### ⚙️ Project Workflow

    1. Historical flood data collection.
    2. Data cleaning and preprocessing.
    3. Exploratory Data Analysis.
    4. Random Forest model training.
    5. Model evaluation.
    6. Interactive Streamlit dashboard.

    ### 🛠️ Technologies Used

    | Technology | Purpose |
    |---|---|
    | Python | Main programming language |
    | Pandas, NumPy | Data processing |
    | Scikit-learn | Machine learning |
    | Random Forest | Classification |
    | Streamlit | Dashboard development |
    | Plotly | Interactive charts |
    | Folium | Geographic visualization |
    | Matplotlib | Evaluation graphs |

    ### 📂 Dataset

    INDOFLOODS historical flood dataset.

    ### 🎯 Main Features

    - Historical flood event analysis
    - Flood type classification
    - Interactive India monitoring station map
    - Model evaluation visualizations
    """)

    st.warning(
        "Educational demonstration only. This project does not "
        "forecast future floods or provide emergency warnings."
    )


# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "DisasterAI | Historical Flood Analysis & Classification | Educational AIML Project"
)


# 🌊 DisasterAI – Intelligent Flood Analysis Platform

An AI/ML-based educational project for historical flood data analysis and flood type classification in India.

## 📌 Project Overview

DisasterAI analyzes historical flood events using Machine Learning and provides an interactive dashboard to explore flood data, monitoring station locations, and model evaluation results.

## 🚀 Features

- Historical flood data analysis
- Flood Type Classification using Random Forest
- Interactive Streamlit dashboard
- India flood monitoring station map
- Confusion Matrix visualization
- Feature Importance visualization
- Historical flood statistics and charts

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Plotly
- Folium
- Matplotlib
- Joblib

## 📂 Project Structure

```text
disaster Ai system/
│
├── data/
│   ├── raw/
│   └── processed_flood_data.csv
│
├── models/
│   └── flood_type_model.pkl
│
├── src/
│   ├── inspect_data.py
│   ├── preprocess_data.py
│   ├── eda.py
│   ├── train_model.py
│   ├── test_model.py
│   ├── model_evaluation.py
│   └── create_flood_map.py
│
├── reports/
│   ├── figures/
│   └── india_flood_map.html
│
├── app.py
├── requirements.txt
└── README.md
```

## ⚙️ Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Open the project folder:

```bash
cd "disaster Ai system"
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## ▶️ Run the Project

```bash
streamlit run app.py
```

## 🤖 Machine Learning Model

Algorithm: Random Forest Classifier

Task: Historical Flood Type Classification

Evaluation Metrics:
- Accuracy
- Precision
- Recall
- F1-score

## 📊 Model Evaluation

The project generates:

- Confusion Matrix
- Feature Importance Graph

Run evaluation:

```bash
python src/model_evaluation.py
```

## 📍 Dataset

INDOFLOODS historical flood dataset:

https://zenodo.org/records/14584655

## ⚠️ Disclaimer

Educational demonstration only. This model classifies historical event characteristics; it does not forecast future floods or provide emergency warnings.

## 👨‍💻 Author

Ronit Sharma

B.Tech – Artificial Intelligence and Machine Learning

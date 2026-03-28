import streamlit as st
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
import numpy as np

# Load all trained models
adulterant_model = joblib.load('adulterant_model.pkl')
severity_model = joblib.load('severity_model.pkl')
action_model = joblib.load('action_taken_model.pkl')

# Initialize label encoders
data = data = pd.read_csv('data/cleaned_food_adulteration_data.csv')


product_encoder = LabelEncoder()
adulterant_encoder = LabelEncoder()
product_encoder.fit(data['product_name'])
adulterant_encoder.fit(data['adulterant'])

# Title
st.title("Food Adulteration Dashboard")

# Dashboard Section
st.header("Data Overview")
data_sample =data = pd.read_csv('data/cleaned_food_adulteration_data.csv')


st.write("Sample Data:", data_sample.head())

# Charts
st.subheader("Adulterant Frequency")
adulterant_counts = data_sample['adulterant'].value_counts()
chart_data = {
    "type": "bar",
    "data": {
        "labels": adulterant_counts.index.tolist(),
        "datasets": [{
            "label": "Frequency",
            "data": adulterant_counts.values.tolist(),
            "backgroundColor": ["#FF6384", "#36A2EB", "#FFCE56", "#4BC0C0", "#9966FF", "#FF9F40"]
        }]
    },
    "options": {
        "plugins": {
            "title": {"display": True, "text": "Adulterant Distribution"}
        }
    }
}
st.write(chart_data, unsafe_allow_html=True)

st.subheader("Severity Distribution")
severity_counts = data_sample['severity'].value_counts().sort_index()
pie_data = {
    "type": "pie",
    "data": {
        "labels": ["Minor", "Moderate", "Severe"],
        "datasets": [{
            "data": severity_counts.values.tolist(),
            "backgroundColor": ["#FF6384", "#36A2EB", "#FFCE56"]
        }]
    },
    "options": {
        "plugins": {
            "title": {"display": True, "text": "Severity Distribution"}
        }
    }
}
st.write(pie_data, unsafe_allow_html=True)

# Prediction Section
st.header("Predict New Case")
product_name = st.text_input("Product Name (e.g., Butter, or new item)", "Butter")
adulterant = st.text_input("Adulterant (e.g., Artificial sweeteners, or new item)", "Artificial sweeteners")
severity = st.slider("Severity (0 = Minor, 1 = Moderate, 2 = Severe)", 0, 2, 1)
month = st.slider("Detection Month (1-12)", 1, 12, 7)

try:
    product_encoded = product_encoder.transform([product_name])[0]
except ValueError:
    product_encoded = len(product_encoder.classes_)
    product_encoder.classes_ = np.append(product_encoder.classes_, product_name)

try:
    adulterant_encoded = adulterant_encoder.transform([adulterant])[0]
except ValueError:
    adulterant_encoded = len(adulterant_encoder.classes_)
    adulterant_encoder.classes_ = np.append(adulterant_encoder.classes_, adulterant)

input_data = pd.DataFrame({
    'product_name': [product_encoded],
    'brand': [0],
    'category': [0],
    'adulterant': [adulterant_encoded],
    'detection_method': [0],
    'severity': [severity],
    'month': [month]
})

if st.button("Predict All"):
    pred_adulterant = adulterant_model.predict(input_data)
    adulterant_reverse_map = {i: cls for i, cls in enumerate(adulterant_encoder.classes_)}
    pred_adulterant_str = adulterant_reverse_map[pred_adulterant[0]]

    pred_severity = severity_model.predict(input_data)
    severity_map = {0: "Minor", 1: "Moderate", 2: "Severe"}

    pred_action = action_model.predict(input_data)
    action_map = {0: "Fine Imposed", 1: "Investigation Launched", 2: "Product Recall", 3: "Warning Issued"}

    st.write(f"Predicted Adulterant: {pred_adulterant_str}")
    st.write(f"Predicted Severity: {severity_map[pred_severity[0]]}")
    st.write(f"Predicted Action: {action_map[pred_action[0]]}")




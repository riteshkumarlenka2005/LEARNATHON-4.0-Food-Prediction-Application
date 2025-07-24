import pandas as pd
import joblib
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score

# Load the test data
X_test = pd.read_csv('X_test.csv')
y_test = pd.read_csv('y_test.csv')['health_risk']

# Try to load the saved model
try:
    model = joblib.load('health_risk_xgboost_model.pkl')
    print("Model loaded successfully!")

    # Predict and evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy of loaded XGBoost model: {accuracy:.2f}")

except Exception as e:
    print(f"Error loading model: {e}")
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load the preprocessed data
data = pd.read_csv('preprocessed_data.csv')

# Define features and target
X = data[['product_name', 'brand', 'category', 'adulterant', 'detection_method', 'severity', 'month']]
y = data['health_risk']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train XGBoost with class weighting
model = XGBClassifier(random_state=42, scale_pos_weight=1.5)  # Adjusts for imbalance
model.fit(X_train, y_train)

# Predict and evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy with XGBoost: {accuracy:.2f}")

# Save the model
import joblib
joblib.dump(model, 'health_risk_xgboost_model.pkl')
print("Model saved as 'health_risk_xgboost_model.pkl'")
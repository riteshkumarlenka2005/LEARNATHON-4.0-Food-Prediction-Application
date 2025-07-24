import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier

# Load the train and test data
X_train = pd.read_csv('X_train.csv')
X_test = pd.read_csv('X_test.csv')
y_train = pd.read_csv('y_train.csv')['health_risk']
y_test = pd.read_csv('y_test.csv')['health_risk']

# Train a new model to ensure it works
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save the model with a different name to avoid overwrite issues
joblib.dump(model, 'health_risk_model_verified.pkl')
print("Model saved as 'health_risk_model_verified.pkl'")

# Load and test the saved model
loaded_model = joblib.load('health_risk_model_verified.pkl')
y_pred = loaded_model.predict(X_test)
accuracy = (y_pred == y_test).mean()
print(f"Accuracy of loaded model: {accuracy:.2f}")
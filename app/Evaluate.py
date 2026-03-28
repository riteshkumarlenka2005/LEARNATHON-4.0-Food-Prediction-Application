import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import classification_report
import joblib

# Load the train and test data
X_train = pd.read_csv('X_train.csv')
X_test = pd.read_csv('X_test.csv')
y_train = pd.read_csv('y_train.csv')['health_risk']
y_test = pd.read_csv('y_test.csv')['health_risk']

# Load the saved model
model = joblib.load('health_risk_model.pkl')

# Evaluate on test data
y_pred = model.predict(X_test)
print("Classification Report on Test Data:")
print(classification_report(y_test, y_pred))

# Cross-validation
cv_scores = cross_val_score(model, pd.concat([X_train, X_test]), pd.concat([y_train, y_test]), cv=5)
print(f"Cross-validation Scores: {cv_scores.mean():.2f} (+/- {cv_scores.std() * 2:.2f})")

# Try a tuned model (increase n_estimators)
tuned_model = RandomForestClassifier(n_estimators=200, random_state=42)
tuned_model.fit(X_train, y_train)
y_pred_tuned = tuned_model.predict(X_test)
accuracy_tuned = (y_pred_tuned == y_test).mean()
print(f"Tuned Model Accuracy: {accuracy_tuned:.2f}")
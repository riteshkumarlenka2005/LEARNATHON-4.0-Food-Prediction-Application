import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

# Load data
data = pd.read_csv('preprocessed_data.csv')

# Features
X = data[['product_name', 'brand', 'category', 'adulterant', 'detection_method', 'severity', 'month']]

# Train models for each target
targets = ['adulterant', 'severity', 'action_taken']

for target in targets:
    y = data[target]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Predict and evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy for {target}: {accuracy:.2f}")
    
    # Save model
    joblib.dump(model, f'{target}_model.pkl')
    print(f"Model saved as '{target}_model.pkl'")

print("All models trained and saved!")
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

# Load the train and test data
X_train = pd.read_csv('X_train.csv')
X_test = pd.read_csv('X_test.csv')
y_train = pd.read_csv('y_train.csv')['health_risk']
y_test = pd.read_csv('y_test.csv')['health_risk']

# Load the verified model
model = joblib.load('health_risk_model_verified.pkl')

# Check feature importance
feature_importance = pd.DataFrame({
    'feature': X_train.columns,
    'importance': model.feature_importances_
})
print("Feature Importance:")
print(feature_importance.sort_values('importance', ascending=False))

# Tune the model with GridSearchCV
param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [10, 20, 30, None],
    'min_samples_split': [2, 5, 10]
}
grid_search = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=5, scoring='accuracy')
grid_search.fit(X_train, y_train)

# Best parameters and score
print("Best Parameters:", grid_search.best_params_)
print("Best Cross-Validation Score:", grid_search.best_score_)

# Evaluate on test data with best model
best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test)
accuracy = (y_pred == y_test).mean()
print(f"Accuracy with tuned model: {accuracy:.2f}")
import pandas as pd
from sklearn.model_selection import train_test_split

# Load the preprocessed data
data = pd.read_csv('preprocessed_data.csv')

# Define features and target
X = data[['product_name', 'brand', 'category', 'adulterant', 'detection_method', 'severity', 'month']]
y = data['health_risk']

# Split the data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Save the splits
X_train.to_csv('X_train.csv', index=False)
X_test.to_csv('X_test.csv', index=False)
y_train.to_csv('y_train.csv', index=False)
y_test.to_csv('y_test.csv', index=False)

# Display shapes to verify
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)
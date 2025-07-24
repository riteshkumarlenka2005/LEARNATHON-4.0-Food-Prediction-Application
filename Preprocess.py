import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Load the dataset
data = pd.read_csv('cleaned_food_adulteration_data.csv')

# Encode categorical variables
le_product = LabelEncoder()
le_brand = LabelEncoder()
le_category = LabelEncoder()
le_adulterant = LabelEncoder()
le_method = LabelEncoder()

data['product_name'] = le_product.fit_transform(data['product_name'])
data['brand'] = le_brand.fit_transform(data['brand'])
data['category'] = le_category.fit_transform(data['category'])
data['adulterant'] = le_adulterant.fit_transform(data['adulterant'])
data['detection_method'] = le_method.fit_transform(data['detection_method'])

# Convert detection_date to month
data['detection_date'] = pd.to_datetime(data['detection_date'])
data['month'] = data['detection_date'].dt.month

# Display the first 5 rows to check changes
print(data.head())

# Save the preprocessed data
data.to_csv('preprocessed_data.csv', index=False)
print("Preprocessed data saved as 'preprocessed_data.csv'")

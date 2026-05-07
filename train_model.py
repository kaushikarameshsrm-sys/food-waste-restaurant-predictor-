import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# Load dataset
df = pd.read_csv('data/foodDemand_train/train.csv')

print("First 5 rows:")
print(df.head())

print("\nColumns:")
print(df.columns)

# Create waste column
df['waste'] = df['num_orders'] * np.random.uniform(0.05, 0.2, size=len(df))

print("\nWaste column added:")
print(df[['num_orders', 'waste']].head())


# Features and target
X = df[['week', 'checkout_price', 'base_price', 'num_orders']]
y = df['waste']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model
model = RandomForestRegressor()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
error = mean_absolute_error(y_test, y_pred)

print("\nModel trained successfully!")
print("Mean Absolute Error:", error)
import pickle

# Save model
with open('model/food_waste_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("Model saved successfully!")  
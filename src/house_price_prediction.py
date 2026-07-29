import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load dataset
df = pd.read_csv("data/train.csv")

print(df.head())

# Select only numeric columns
df = df.select_dtypes(include=np.number)

# Fill missing values
df = df.fillna(df.mean())

# Features and target
X = df.drop("SalePrice", axis=1)
y = df["SalePrice"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = LinearRegression()

model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# R2 Score
score = r2_score(y_test, predictions)

print("R² Score:", score)

# Plot
plt.figure(figsize=(8,6))
plt.scatter(y_test, predictions)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted House Prices")
plt.show() 
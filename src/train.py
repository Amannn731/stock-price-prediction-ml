import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import yfinance as yf
import joblib

# 📥 Download stock data (Apple)
df = yf.download("AAPL", start="2015-01-01", end="2024-01-01")

# Reset index
df.reset_index(inplace=True)

# Features & Target
df['Target'] = df['Close'].shift(-1)
df.dropna(inplace=True)

X = df[['Open', 'High', 'Low', 'Volume']]
y = df['Target']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# Model
model = RandomForestRegressor(n_estimators=100)
model.fit(X_train, y_train)

# Prediction
preds = model.predict(X_test)

# Evaluation
mse = mean_squared_error(y_test, preds)
print(f"Model MSE: {mse}")

# Save model
joblib.dump(model, "model.pkl")

print("✅ Model trained and saved!")
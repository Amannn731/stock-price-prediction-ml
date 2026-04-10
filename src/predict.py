import joblib
import pandas as pd

# Load model
model = joblib.load("model.pkl")

# Example input
data = pd.DataFrame({
    "Open": [150],
    "High": [155],
    "Low": [149],
    "Volume": [1000000]
})

prediction = model.predict(data)
print(f"Predicted Next Close Price: {prediction[0]}")
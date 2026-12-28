# Import required libraries
import joblib
import pandas as pd
from pathlib import Path

# Find the main project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Define the saved model path
MODEL_PATH = BASE_DIR / "models" / "kmeans_pipeline.joblib"

# Load the trained K-Means pipeline
model = joblib.load(MODEL_PATH)

# Function to predict customer segment
def predict_customer(income, spending_score):

    # Create input data for the new customer
    customer = pd.DataFrame({
        'Annual Income (k$)': [income],
        'Spending Score (1-100)': [spending_score]
    })

    # Predict customer cluster
    prediction = model.predict(customer)

    # Return predicted cluster
    return prediction[0]


# Test with a new customer
income = 85
spending_score = 80

# Get prediction
result = predict_customer(income, spending_score)

# Display result
print("Customer Annual Income:", income)
print("Customer Spending Score:", spending_score)
print("Predicted Customer Cluster:", result)
# Test multiple new customers

customers = [
    (85, 80),
    (25, 20),
    (90, 15)
]

# Predict the cluster for each customer
for income, spending_score in customers:

    result = predict_customer(income, spending_score)

    print("--------------------------------")
    print("Annual Income:", income)
    print("Spending Score:", spending_score)
    print("Predicted Cluster:", result)
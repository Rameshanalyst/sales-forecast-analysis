import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

# Load dataset
df = pd.read_csv(r"C:\Users\vatta\OneDrive\Desktop\sales\Advertising And Sales.csv")

# Check column names
print(df.columns)

# Features
X = df[["TV", "Radio", "Newspaper"]]

# Target
y = df["Sales"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Save model
joblib.dump(model, "model/sales_model.pkl")

print("Model saved successfully!")
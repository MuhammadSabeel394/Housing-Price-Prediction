
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# 1. Load Dataset
print("Loading dataset...")

df = pd.read_csv("housing.csv")

print("Dataset loaded successfully!")
print("Dataset Shape:", df.shape)

# 2. Data Preprocessing
print("\nChecking missing values:")
print(df.isnull().sum())

df = df.drop_duplicates()
df = df.fillna(df.median(numeric_only=True))

print("\nData preprocessing completed!")

# 3. Separate Features and Target
X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]

print("\nFeatures:")
print(X.columns.tolist())

# 4. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# 5. Create Model
model = Pipeline([
    ("scaler", StandardScaler()),
    ("regressor", LinearRegression())
])

# 6. Train Model
print("\nTraining Linear Regression model...")

model.fit(X_train, y_train)

print("Model training completed!")

# 7. Make Predictions
y_pred = model.predict(X_test)

# 8. Evaluate Model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n========== MODEL RESULTS ==========")
print(f"MAE: {mae:.4f}")
print(f"MSE: {mse:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R2 Score: {r2:.4f}")
print("===================================")

# 9. Save Model
joblib.dump(model, "house_price_model.pkl")

print("\nModel saved successfully!")

# 10. Actual vs Predicted Graph
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.4)
plt.xlabel("Actual House Prices")
plt.ylabel("Predicted House Prices")
plt.title("Actual vs Predicted House Prices")
plt.savefig("actual_vs_predicted.png")
plt.close()

# 11. Residual Distribution
residuals = y_test - y_pred

plt.figure(figsize=(8, 6))
sns.histplot(residuals, kde=True)
plt.xlabel("Prediction Error")
plt.title("Residual Distribution")
plt.savefig("residual_distribution.png")
plt.close()

# 12. Correlation Heatmap
plt.figure(figsize=(10, 7))
sns.heatmap(
    df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Housing Dataset Correlation")
plt.tight_layout()
plt.savefig("correlation_heatmap.png")
plt.close()

print("\nGraphs generated successfully!")
print("\nPROJECT TRAINING COMPLETED!")

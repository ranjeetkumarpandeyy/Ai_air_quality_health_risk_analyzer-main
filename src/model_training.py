import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score


def train_and_save_model(data_path="data/processed/df_clean.csv",
                         model_path="models/aqi_prediction_model.pkl"):

    print("Loading cleaned dataset...")
    df = pd.read_csv(data_path, parse_dates=["date"])

    # 🔹 Ensure column names match training features
    df = df.rename(columns={"pm2.5": "pm25"})  # in case dot exists

    # 🔹 Features used for ML
    feature_cols = [
        "pm25", "pm10", "no2", "so2", "co", "o3",
        "temperature", "humidity", "wind_speed", "pm25_7d_avg"
    ]

    target_col = "aqi"

    print("Preparing features and target...")
    X = df[feature_cols]
    y = df[target_col]

    # 🔹 Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("Training Linear Regression model...")
    model = LinearRegression()
    model.fit(X_train, y_train)

    # 🔹 Evaluation
    y_pred = model.predict(X_test)

    print("\nModel Performance:")
    print("MAE:", mean_absolute_error(y_test, y_pred))
    print("R² Score:", r2_score(y_test, y_pred))

    # 🔹 Save model
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, model_path)

    print(f"\nModel saved successfully at: {model_path}")

    return model


# Allow running directly from terminal
if __name__ == "__main__":
    train_and_save_model()
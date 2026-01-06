import pandas as pd
import numpy as np
import os
import sys
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge

# --- 1. Setup and Load Data ---
def load_data():
    """Loads meter and weather data."""
    try:
        # Define file names
        meter_file = "C:/Users/nekka/Downloads/Meter_hour_data.csv"
        weather_file = "C:/Users/nekka/Downloads/weather_hourly_data.csv"
        
        # Check if files exist in the current directory
        if not os.path.exists(meter_file) or not os.path.exists(weather_file):
            # This is the error message you received, indicating the file check failed.
            print("Error: Ensure 'Meter_hour_data.csv' and 'weather_hourly_data.csv' are in the same directory as this script.")
            sys.exit(1)

        # Load data
        df_meter = pd.read_csv(meter_file)
        df_weather = pd.read_csv(weather_file)
        return df_meter, df_weather
    except Exception as e:
        print(f"Error loading data: {e}")
        sys.exit(1)

# --- 2. Data Cleaning and Preprocessing ---
def preprocess_data(df_meter, df_weather):
    """Cleans, preprocesses, and merges the datasets."""
    print("\n--- Cleaning and Preprocessing Data ---")

    # Clean Meter Data
    df_meter = df_meter.drop(columns=[df_meter.columns[0]], errors='ignore')
    df_meter['DATETIMES'] = pd.to_datetime(df_meter['DATETIMES'])
    df_meter = df_meter.rename(columns={'DATETIMES': 'datetime'})

    # Clean Weather Data
    df_weather = df_weather.drop(columns=[df_weather.columns[0]], errors='ignore')
    df_weather['datetime'] = pd.to_datetime(df_weather['datetime'])
    weather_cols = ['datetime', 'temp', 'humidity', 'dew', 'feelslike']
    df_weather = df_weather[weather_cols]

    # Handle NaNs in weather data (Fill with mean)
    df_weather = df_weather.fillna(df_weather['temp'].mean()) 

    # Merge datasets
    df_merged = pd.merge(df_meter, df_weather, on='datetime', how='left')
    df_merged = df_merged.fillna(df_merged.mean(numeric_only=True))

    # Feature Engineering (Time-based features)
    df_merged['Hour'] = df_merged['datetime'].dt.hour
    df_merged['DayOfWeek'] = df_merged['datetime'].dt.dayofweek
    df_merged['Month'] = df_merged['datetime'].dt.month

    # Encode ServiceconnId 
    le = LabelEncoder()
    df_merged['ServiceconnId_Encoded'] = le.fit_transform(df_merged['ServiceconnId'].astype(str))
    
    print(f"Total merged records: {len(df_merged)}")
    return df_merged, le

# --- 3. Data Splitting and Scaling ---
def split_and_scale(df_merged):
    """Splits data and scales features."""
    # Define features and target
    X = df_merged[['ServiceconnId_Encoded', 'temp', 'humidity', 'dew', 'feelslike', 'Hour', 'DayOfWeek', 'Month']]
    y = df_merged['Block_kwh']

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"Training set size: {X_train.shape[0]}")
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

# --- 4. Model Training and Evaluation ---
def train_and_evaluate(model, X_train, X_test, y_train, y_test, model_name):
    """Trains the model and prints metrics."""
    print(f'\n--- Training {model_name} ---')
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    # Evaluate metrics
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f'{model_name} MSE: {mse:.4f}')
    print(f'{model_name} R2 Score: {r2:.4f}')
    
    return model, r2

# --- 5. Main Execution Block ---
def main():
    df_meter, df_weather = load_data()
    # Note: We run preprocessing inside main to get the final df_merged and le objects
    df_merged, le = preprocess_data(df_meter, df_weather) 
    X_train_scaled, X_test_scaled, y_train, y_test, scaler = split_and_scale(df_merged)

    results = {}

    # 5.1 Ridge Regression (A linear model for continuous data)
    ridge_model = Ridge(alpha=1.0)
    ridge_model, ridge_r2 = train_and_evaluate(
        ridge_model, X_train_scaled, X_test_scaled, y_train, y_test, 'Ridge Regression'
    )
    results['Ridge Regression'] = {'model': ridge_model, 'r2': ridge_r2}

    # 5.2 Random Forest Regressor
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1, max_depth=10)
    rf_model, rf_r2 = train_and_evaluate(
        rf_model, X_train_scaled, X_test_scaled, y_train, y_test, 'Random Forest Regressor'
    )
    results['Random Forest Regressor'] = {'model': rf_model, 'r2': rf_r2}

    # 5.3 Gradient Boosting Regressor
    gb_model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
    gb_model, gb_r2 = train_and_evaluate(
        gb_model, X_train_scaled, X_test_scaled, y_train, y_test, 'Gradient Boosting Regressor'
    )
    results['Gradient Boosting Regressor'] = {'model': gb_model, 'r2': gb_r2}

    # Summarize best model
    best_model_name = max(results, key=lambda k: results[k]['r2'])
    best_model = results[best_model_name]['model']
    print(f"\n\nBEST MODEL (based on R2 Score): {best_model_name} with R2 = {results[best_model_name]['r2']:.4f}")

    # --- Save Artifacts for Deployment ---
    joblib.dump(best_model, 'best_consumption_model.pkl')
    joblib.dump(scaler, 'scaler.pkl')
    joblib.dump(le, 'service_id_encoder.pkl')
    
    print('\nModel, scaler, and encoder successfully saved for web deployment.')


if __name__ == "__main__":
    # This ensures the main function runs when the script is executed
    main()
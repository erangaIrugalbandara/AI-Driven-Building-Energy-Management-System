"""
LSTM Energy Prediction Model Wrapper
Loads and runs LSTM model for energy forecasting
"""

import numpy as np
import joblib
from tensorflow.keras.models import load_model
from pathlib import Path


class LSTMPredictor:
    """
    Wrapper for LSTM energy prediction model
    """

    def __init__(self, model_path: str, scaler_X_path: str,
                 scaler_y_path: str, feature_cols_path: str):
        """
        Initialize LSTM predictor

        Args:
            model_path: Path to LSTM .h5 model
            scaler_X_path: Path to input scaler
            scaler_y_path: Path to output scaler
            feature_cols_path: Path to feature columns
        """
        self.model = load_model(model_path)
        self.scaler_X = joblib.load(scaler_X_path)
        self.scaler_y = joblib.load(scaler_y_path)
        self.feature_cols = np.load(feature_cols_path, allow_pickle=True)

        print(f"✓ LSTM model loaded: {self.model.count_params():,} parameters")
        print(f"✓ Features: {len(self.feature_cols)}")

    def predict_next_24h(self, current_state: dict) -> np.ndarray:
        """
        Predict energy for next 24 hours

        Args:
            current_state: Dictionary with current building state

        Returns:
            Array of 24 predicted energy values
        """
        # Create feature vector for next 24 hours
        predictions = []

        for hour_ahead in range(1, 25):
            features = self._create_features(current_state, hour_ahead)

            # Scale features
            features_scaled = self.scaler_X.transform(features.reshape(1, -1))

            # Create sequence (24 timesteps)
            # For simplicity, we'll repeat the current features
            sequence = np.repeat(features_scaled, 24, axis=0).reshape(1, 24, -1)

            # Predict
            pred_scaled = self.model.predict(sequence, verbose=0)
            pred = self.scaler_y.inverse_transform(pred_scaled)[0][0]

            predictions.append(max(0, pred))  # Ensure non-negative

        return np.array(predictions)

    def _create_features(self, state: dict, hour_ahead: int) -> np.ndarray:
        """
        Create feature vector from current state

        Args:
            state: Current state dictionary
            hour_ahead: Hours into future

        Returns:
            Feature array
        """
        # Extract state values
        temp = state.get('current_temp', 22.5)
        outdoor_temp = state.get('outdoor_temp', 20.0)
        hour = (state.get('hour', 9) + hour_ahead) % 24
        day = state.get('day', 0)

        # Create features (simplified - matches your feature set)
        features = np.array([
            outdoor_temp,  # air_temperature
            outdoor_temp - 5,  # dew_temperature
            101.3,  # sea_level_pressure
            5.0,  # wind_speed
            50.0,  # cloud_coverage
            np.sin(2 * np.pi * hour / 24),  # hour_sin
            np.cos(2 * np.pi * hour / 24),  # hour_cos
            np.sin(2 * np.pi * day / 31),  # day_sin
            np.cos(2 * np.pi * day / 31),  # day_cos
            np.sin(2 * np.pi * (day % 12) / 12),  # month_sin
            np.cos(2 * np.pi * (day % 12) / 12),  # month_cos
            np.sin(2 * np.pi * (day % 7) / 7),  # weekday_sin
            np.cos(2 * np.pi * (day % 7) / 7),  # weekday_cos
            temp,  # lag_1
            temp,  # lag_2
            temp,  # lag_3
            temp,  # lag_6
            temp,  # lag_12
            temp,  # lag_24
            temp,  # rolling_mean_24
            5.0  # rolling_std_24
        ])

        return features

    def get_model_info(self) -> dict:
        """Get model information"""
        return {
            'total_parameters': int(self.model.count_params()),
            'input_features': len(self.feature_cols),
            'architecture': 'LSTM (128-64) + Dense',
            'lookback_window': 24
        }
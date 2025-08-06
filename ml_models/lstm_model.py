"""
LSTM Model for Stock Price Prediction
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import MinMaxScaler
import logging
from typing import Dict, List, Optional, Tuple
import os
from config import MODEL_PATHS

logger = logging.getLogger(__name__)

class LSTMModel:
    """LSTM model for stock price prediction"""
    
    def __init__(self, sequence_length: int = 60, prediction_days: int = 30):
        self.sequence_length = sequence_length
        self.prediction_days = prediction_days
        self.model = None
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.is_trained = False
        
        # Create models directory if it doesn't exist
        os.makedirs(os.path.dirname(MODEL_PATHS['lstm']), exist_ok=True)
    
    def prepare_data(self, data: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare data for LSTM model
        
        Args:
            data: DataFrame with OHLCV data
            
        Returns:
            Tuple of (X, y) arrays
        """
        try:
            # Use only closing prices for now
            prices = data['Close'].values.reshape(-1, 1)
            
            # Scale the data
            scaled_prices = self.scaler.fit_transform(prices)
            
            # Create sequences
            X, y = [], []
            
            for i in range(self.sequence_length, len(scaled_prices) - self.prediction_days + 1):
                X.append(scaled_prices[i-self.sequence_length:i])
                y.append(scaled_prices[i:i+self.prediction_days])
            
            return np.array(X), np.array(y)
            
        except Exception as e:
            logger.error(f"Error preparing LSTM data: {str(e)}")
            return np.array([]), np.array([])
    
    def build_model(self, input_shape: Tuple[int, int]) -> Sequential:
        """
        Build LSTM model architecture
        
        Args:
            input_shape: Shape of input data (sequence_length, features)
            
        Returns:
            Compiled LSTM model
        """
        try:
            # Use Input layer for modern Keras syntax
            model = Sequential([
                Input(shape=input_shape),  # Modern way to specify input shape
                LSTM(units=50, return_sequences=True),
                Dropout(0.2),
                LSTM(units=50, return_sequences=True),
                Dropout(0.2),
                LSTM(units=50, return_sequences=False),
                Dropout(0.2),
                Dense(units=25),
                Dense(units=self.prediction_days)
            ])
            
            model.compile(
                optimizer=Adam(learning_rate=0.001),
                loss='mean_squared_error',
                metrics=['mae']
            )
            
            return model
            
        except Exception as e:
            logger.error(f"Error building LSTM model: {str(e)}")
            return None
    
    def train(self, data: pd.DataFrame, epochs: int = 50, batch_size: int = 32) -> bool:
        """
        Train the LSTM model
        
        Args:
            data: Training data
            epochs: Number of training epochs
            batch_size: Batch size for training
            
        Returns:
            True if training successful, False otherwise
        """
        try:
            if data.empty:
                logger.error("No data provided for training")
                return False
            
            # Prepare data
            X, y = self.prepare_data(data)
            
            if len(X) == 0 or len(y) == 0:
                logger.error("Failed to prepare data for training")
                return False
            
            # Split data into train and validation
            split_idx = int(0.8 * len(X))
            X_train, X_val = X[:split_idx], X[split_idx:]
            y_train, y_val = y[:split_idx], y[split_idx:]
            
            # Build model
            self.model = self.build_model((X.shape[1], X.shape[2]))
            
            if self.model is None:
                return False
            
            # Train model
            history = self.model.fit(
                X_train, y_train,
                epochs=epochs,
                batch_size=batch_size,
                validation_data=(X_val, y_val),
                verbose=0
            )
            
            self.is_trained = True
            
            # Save model
            self.save_model()
            
            logger.info(f"LSTM model trained successfully. Final loss: {history.history['loss'][-1]:.4f}")
            return True
            
        except Exception as e:
            logger.error(f"Error training LSTM model: {str(e)}")
            return False
    
    def predict(self, data: pd.DataFrame) -> Dict:
        """
        Make predictions using the trained LSTM model
        
        Args:
            data: Input data for prediction
            
        Returns:
            Dictionary with prediction results
        """
        try:
            if not self.is_trained or self.model is None:
                logger.error("Model not trained. Please train the model first.")
                return {}
            
            if data.empty:
                logger.error("No data provided for prediction")
                return {}
            
            # Prepare data for prediction
            prices = data['Close'].values.reshape(-1, 1)
            
            # Check if scaler is fitted, if not, fit it
            try:
                scaled_prices = self.scaler.transform(prices)
            except:
                # If scaler is not fitted, fit it first
                logger.warning("Scaler not fitted, fitting with current data")
                scaled_prices = self.scaler.fit_transform(prices)
            
            # Get the last sequence
            last_sequence = scaled_prices[-self.sequence_length:].reshape(1, self.sequence_length, 1)
            
            # Make prediction
            scaled_prediction = self.model.predict(last_sequence, verbose=0)
            
            # Inverse transform to get actual prices
            prediction = self.scaler.inverse_transform(scaled_prediction)
            
            # Calculate prediction metrics
            current_price = prices[-1][0]
            predicted_prices = prediction[0]
            
            # Calculate percentage changes
            price_changes = []
            for pred_price in predicted_prices:
                change = ((pred_price - current_price) / current_price) * 100
                price_changes.append(change)
            
            # Calculate confidence based on model performance
            confidence = self._calculate_confidence(data)
            
            return {
                'predicted_prices': predicted_prices.tolist(),
                'price_changes': price_changes,
                'avg_change': np.mean(price_changes),
                'max_change': np.max(price_changes),
                'min_change': np.min(price_changes),
                'confidence': confidence,
                'model_type': 'lstm',
                'prediction_days': self.prediction_days
            }
            
        except Exception as e:
            logger.error(f"Error making LSTM prediction: {str(e)}")
            return {}
    
    def _calculate_confidence(self, data: pd.DataFrame) -> float:
        """
        Calculate prediction confidence based on recent model performance
        
        Args:
            data: Historical data
            
        Returns:
            Confidence score (0-100)
        """
        try:
            # Simple confidence calculation based on data quality
            # In a real implementation, this would use validation metrics
            
            # Check data quality
            data_quality = 0
            
            # Check for sufficient data
            if len(data) >= self.sequence_length + self.prediction_days:
                data_quality += 30
            
            # Check for recent data
            if len(data) >= 252:  # At least 1 year
                data_quality += 20
            
            # Check for price volatility (lower volatility = higher confidence)
            returns = data['Close'].pct_change().dropna()
            volatility = returns.std()
            
            if volatility < 0.02:  # Low volatility
                data_quality += 25
            elif volatility < 0.04:  # Medium volatility
                data_quality += 15
            else:  # High volatility
                data_quality += 5
            
            # Check for data consistency
            if not data['Close'].isnull().any():
                data_quality += 25
            
            return min(100, data_quality)
            
        except Exception as e:
            logger.error(f"Error calculating confidence: {str(e)}")
            return 50.0
    
    def save_model(self) -> bool:
        """
        Save the trained model
        
        Returns:
            True if saved successfully, False otherwise
        """
        try:
            if self.model is not None:
                self.model.save(MODEL_PATHS['lstm'])
                logger.info("LSTM model saved successfully")
                return True
            return False
            
        except Exception as e:
            logger.error(f"Error saving LSTM model: {str(e)}")
            return False
    
    def load_model(self) -> bool:
        """
        Load a pre-trained model
        
        Returns:
            True if loaded successfully, False otherwise
        """
        try:
            if os.path.exists(MODEL_PATHS['lstm']):
                self.model = load_model(MODEL_PATHS['lstm'])
                self.is_trained = True
                logger.info("LSTM model loaded successfully")
                return True
            else:
                logger.warning("No pre-trained LSTM model found")
                return False
                
        except Exception as e:
            logger.error(f"Error loading LSTM model: {str(e)}")
            return False
    
    def get_model_summary(self) -> Dict:
        """
        Get model summary information
        
        Returns:
            Dictionary with model information
        """
        return {
            'model_type': 'LSTM',
            'sequence_length': self.sequence_length,
            'prediction_days': self.prediction_days,
            'is_trained': self.is_trained,
            'model_path': MODEL_PATHS['lstm'],
            'model_exists': os.path.exists(MODEL_PATHS['lstm'])
        } 
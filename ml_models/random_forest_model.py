"""
Random Forest Model for Stock Price Prediction
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
import pickle
import logging
from typing import Dict, List, Optional, Tuple
import os
from config import MODEL_PATHS

logger = logging.getLogger(__name__)

class RandomForestModel:
    """Random Forest model for stock price prediction"""
    
    def __init__(self, prediction_days: int = 30):
        self.prediction_days = prediction_days
        self.model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
        self.scaler = StandardScaler()
        self.is_trained = False
        
        # Create models directory if it doesn't exist
        os.makedirs(os.path.dirname(MODEL_PATHS['random_forest']), exist_ok=True)
    
    def prepare_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Prepare features for Random Forest model
        
        Args:
            data: DataFrame with OHLCV data and technical indicators
            
        Returns:
            DataFrame with engineered features
        """
        try:
            df = data.copy()
            
            # Price-based features
            df['price_change'] = df['Close'].pct_change()
            df['price_change_2d'] = df['Close'].pct_change(2)
            df['price_change_5d'] = df['Close'].pct_change(5)
            df['price_change_10d'] = df['Close'].pct_change(10)
            
            # Volume features
            df['volume_change'] = df['Volume'].pct_change()
            df['volume_ma_ratio'] = df['Volume'] / df['Volume'].rolling(window=20).mean()
            
            # Technical indicators (if available)
            if 'RSI' in df.columns:
                df['rsi_change'] = df['RSI'].diff()
                df['rsi_ma'] = df['RSI'].rolling(window=14).mean()
            
            if 'MACD' in df.columns:
                df['macd_change'] = df['MACD'].diff()
                df['macd_signal_diff'] = df['MACD'] - df['MACD_Signal']
            
            if 'BB_Upper' in df.columns and 'BB_Lower' in df.columns:
                df['bb_position'] = (df['Close'] - df['BB_Lower']) / (df['BB_Upper'] - df['BB_Lower'])
                df['bb_width'] = df['BB_Upper'] - df['BB_Lower']
            
            # Moving average features
            if 'SMA_20' in df.columns:
                df['sma_20_ratio'] = df['Close'] / df['SMA_20']
                df['sma_20_change'] = df['SMA_20'].pct_change()
            
            if 'SMA_50' in df.columns:
                df['sma_50_ratio'] = df['Close'] / df['SMA_50']
                df['sma_50_change'] = df['SMA_50'].pct_change()
            
            # Volatility features
            df['volatility_5d'] = df['price_change'].rolling(window=5).std()
            df['volatility_20d'] = df['price_change'].rolling(window=20).std()
            
            # Momentum features
            df['momentum_5d'] = df['Close'] / df['Close'].shift(5) - 1
            df['momentum_10d'] = df['Close'] / df['Close'].shift(10) - 1
            df['momentum_20d'] = df['Close'] / df['Close'].shift(20) - 1
            
            # Remove rows with NaN values
            df = df.dropna()
            
            return df
            
        except Exception as e:
            logger.error(f"Error preparing features: {str(e)}")
            return pd.DataFrame()
    
    def prepare_target(self, data: pd.DataFrame) -> pd.Series:
        """
        Prepare target variable for prediction
        
        Args:
            data: DataFrame with price data
            
        Returns:
            Series with target values
        """
        try:
            # Calculate future price change
            future_prices = data['Close'].shift(-self.prediction_days)
            current_prices = data['Close']
            
            # Calculate percentage change
            target = ((future_prices - current_prices) / current_prices) * 100
            
            return target
            
        except Exception as e:
            logger.error(f"Error preparing target: {str(e)}")
            return pd.Series()
    
    def train(self, data: pd.DataFrame) -> bool:
        """
        Train the Random Forest model
        
        Args:
            data: Training data with features and target
            
        Returns:
            True if training successful, False otherwise
        """
        try:
            if data.empty:
                logger.error("No data provided for training")
                return False
            
            # Prepare features
            feature_data = self.prepare_features(data)
            
            if feature_data.empty:
                logger.error("Failed to prepare features")
                return False
            
            # Prepare target
            target = self.prepare_target(data)
            
            if target.empty:
                logger.error("Failed to prepare target")
                return False
            
            # Align features and target
            common_index = feature_data.index.intersection(target.index)
            feature_data = feature_data.loc[common_index]
            target = target.loc[common_index]
            
            if len(feature_data) == 0:
                logger.error("No common data points between features and target")
                return False
            
            # Select features for training
            feature_columns = [
                'price_change', 'price_change_2d', 'price_change_5d', 'price_change_10d',
                'volume_change', 'volume_ma_ratio', 'sma_20_ratio', 'sma_50_ratio',
                'volatility_5d', 'volatility_20d', 'momentum_5d', 'momentum_10d', 'momentum_20d'
            ]
            
            # Add technical indicators if available
            if 'rsi_change' in feature_data.columns:
                feature_columns.extend(['rsi_change', 'rsi_ma'])
            
            if 'macd_change' in feature_data.columns:
                feature_columns.extend(['macd_change', 'macd_signal_diff'])
            
            if 'bb_position' in feature_data.columns:
                feature_columns.extend(['bb_position', 'bb_width'])
            
            # Filter available features
            available_features = [col for col in feature_columns if col in feature_data.columns]
            
            if len(available_features) < 5:
                logger.error("Insufficient features available for training")
                return False
            
            X = feature_data[available_features]
            y = target
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
            
            # Scale features
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            # Train model
            self.model.fit(X_train_scaled, y_train)
            
            # Evaluate model
            y_pred = self.model.predict(X_test_scaled)
            mse = mean_squared_error(y_test, y_pred)
            mae = mean_absolute_error(y_test, y_pred)
            
            self.is_trained = True
            
            # Save model
            self.save_model()
            
            logger.info(f"Random Forest trained successfully. MSE: {mse:.4f}, MAE: {mae:.4f}")
            return True
            
        except Exception as e:
            logger.error(f"Error training Random Forest model: {str(e)}")
            return False
    
    def predict(self, data: pd.DataFrame) -> Dict:
        """
        Make predictions using the trained Random Forest model
        
        Args:
            data: Input data for prediction
            
        Returns:
            Dictionary with prediction results
        """
        try:
            if not self.is_trained:
                logger.error("Model not trained. Please train the model first.")
                return {}
            
            if data.empty:
                logger.error("No data provided for prediction")
                return {}
            
            # Prepare features
            feature_data = self.prepare_features(data)
            
            if feature_data.empty:
                logger.error("Failed to prepare features for prediction")
                return {}
            
            # Get the most recent data point
            latest_features = feature_data.iloc[-1:]
            
            # Select the same features used in training
            feature_columns = [
                'price_change', 'price_change_2d', 'price_change_5d', 'price_change_10d',
                'volume_change', 'volume_ma_ratio', 'sma_20_ratio', 'sma_50_ratio',
                'volatility_5d', 'volatility_20d', 'momentum_5d', 'momentum_10d', 'momentum_20d'
            ]
            
            # Add technical indicators if available
            if 'rsi_change' in latest_features.columns:
                feature_columns.extend(['rsi_change', 'rsi_ma'])
            
            if 'macd_change' in latest_features.columns:
                feature_columns.extend(['macd_change', 'macd_signal_diff'])
            
            if 'bb_position' in latest_features.columns:
                feature_columns.extend(['bb_position', 'bb_width'])
            
            # Filter available features
            available_features = [col for col in feature_columns if col in latest_features.columns]
            
            if len(available_features) < 5:
                logger.error("Insufficient features available for prediction")
                return {}
            
            X = latest_features[available_features]
            
            # Scale features
            X_scaled = self.scaler.transform(X)
            
            # Make prediction
            prediction = self.model.predict(X_scaled)[0]
            
            # Get feature importance
            feature_importance = dict(zip(available_features, self.model.feature_importances_))
            
            # Calculate confidence based on model performance and feature quality
            confidence = self._calculate_confidence(data, feature_importance)
            
            return {
                'predicted_change': prediction,
                'confidence': confidence,
                'feature_importance': feature_importance,
                'model_type': 'random_forest',
                'prediction_days': self.prediction_days
            }
            
        except Exception as e:
            logger.error(f"Error making Random Forest prediction: {str(e)}")
            return {}
    
    def _calculate_confidence(self, data: pd.DataFrame, feature_importance: Dict) -> float:
        """
        Calculate prediction confidence
        
        Args:
            data: Historical data
            feature_importance: Feature importance scores
            
        Returns:
            Confidence score (0-100)
        """
        try:
            confidence = 0
            
            # Base confidence from data quality
            if len(data) >= 252:  # At least 1 year
                confidence += 30
            
            # Feature quality confidence
            if len(feature_importance) >= 10:
                confidence += 20
            
            # Model stability (based on feature importance distribution)
            importance_values = list(feature_importance.values())
            if importance_values:
                max_importance = max(importance_values)
                if max_importance < 0.3:  # Well-distributed importance
                    confidence += 25
                elif max_importance < 0.5:
                    confidence += 15
                else:
                    confidence += 5
            
            # Data recency
            if len(data) >= 60:  # At least 3 months
                confidence += 15
            
            # Volatility consideration
            returns = data['Close'].pct_change().dropna()
            volatility = returns.std()
            
            if volatility < 0.02:  # Low volatility
                confidence += 10
            elif volatility < 0.04:  # Medium volatility
                confidence += 5
            
            return min(100, confidence)
            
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
            model_data = {
                'model': self.model,
                'scaler': self.scaler,
                'is_trained': self.is_trained
            }
            
            with open(MODEL_PATHS['random_forest'], 'wb') as f:
                pickle.dump(model_data, f)
            
            logger.info("Random Forest model saved successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error saving Random Forest model: {str(e)}")
            return False
    
    def load_model(self) -> bool:
        """
        Load a pre-trained model
        
        Returns:
            True if loaded successfully, False otherwise
        """
        try:
            if os.path.exists(MODEL_PATHS['random_forest']):
                with open(MODEL_PATHS['random_forest'], 'rb') as f:
                    model_data = pickle.load(f)
                
                self.model = model_data['model']
                self.scaler = model_data['scaler']
                self.is_trained = model_data['is_trained']
                
                logger.info("Random Forest model loaded successfully")
                return True
            else:
                logger.warning("No pre-trained Random Forest model found")
                return False
                
        except Exception as e:
            logger.error(f"Error loading Random Forest model: {str(e)}")
            return False
    
    def get_model_summary(self) -> Dict:
        """
        Get model summary information
        
        Returns:
            Dictionary with model information
        """
        return {
            'model_type': 'Random Forest',
            'prediction_days': self.prediction_days,
            'is_trained': self.is_trained,
            'n_estimators': self.model.n_estimators if self.model else None,
            'model_path': MODEL_PATHS['random_forest'],
            'model_exists': os.path.exists(MODEL_PATHS['random_forest'])
        } 
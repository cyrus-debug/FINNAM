"""
Ensemble Model for Stock Price Prediction
Combines predictions from multiple models
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Optional, Tuple
from .lstm_model import LSTMModel
from .random_forest_model import RandomForestModel
# from .xgboost_model import XGBoostModel  # Temporarily disabled due to OpenMP issues
from .transformer_model import TransformerModel

logger = logging.getLogger(__name__)

class EnsembleModel:
    """Ensemble model that combines predictions from multiple models"""
    
    def __init__(self, prediction_days: int = 30):
        self.prediction_days = prediction_days
        
        # Initialize individual models
        self.lstm_model = LSTMModel(prediction_days)
        self.random_forest_model = RandomForestModel(prediction_days)
        # self.xgboost_model = XGBoostModel(prediction_days)  # Temporarily disabled
        self.transformer_model = TransformerModel(prediction_days)
        
        # Ensemble weights (can be optimized)
        self.weights = {
            'lstm': 0.4,
            'random_forest': 0.4,
            # 'xgboost': 0.3,  # Temporarily disabled
            'transformer': 0.2
        }
        
        self.is_trained = False
    
    def train_all_models(self, data: pd.DataFrame) -> bool:
        """Train all individual models"""
        try:
            logger.info("Training ensemble models...")
            
            # Train LSTM model
            lstm_success = self.lstm_model.train(data)
            if lstm_success:
                logger.info("LSTM model trained successfully")
            else:
                logger.warning("LSTM model training failed")
            
            # Train Random Forest model
            rf_success = self.random_forest_model.train(data)
            if rf_success:
                logger.info("Random Forest model trained successfully")
            else:
                logger.warning("Random Forest model training failed")
            
            # Train XGBoost model (temporarily disabled)
            # xgb_success = self.xgboost_model.train(data)
            # if xgb_success:
            #     logger.info("XGBoost model trained successfully")
            # else:
            #     logger.warning("XGBoost model training failed")
            xgb_success = False  # Temporarily disabled
            
            # Train Transformer model (placeholder)
            transformer_success = self.transformer_model.train(data)
            if transformer_success:
                logger.info("Transformer model trained successfully")
            else:
                logger.warning("Transformer model training failed")
            
            # Check if at least some models were trained successfully
            trained_models = sum([lstm_success, rf_success, xgb_success, transformer_success])
            
            if trained_models >= 2:
                self.is_trained = True
                logger.info(f"Ensemble model ready with {trained_models} trained models")
                return True
            else:
                logger.error("Insufficient models trained successfully")
                return False
                
        except Exception as e:
            logger.error(f"Error training ensemble models: {str(e)}")
            return False
    
    def predict(self, data: pd.DataFrame) -> Dict:
        """Make ensemble prediction by combining individual model predictions"""
        try:
            if not self.is_trained:
                logger.error("Ensemble model not trained. Please train the models first.")
                return {}
            
            if data.empty:
                logger.error("No data provided for prediction")
                return {}
            
            # Get predictions from individual models
            predictions = {}
            confidences = {}
            
            # LSTM prediction
            if self.lstm_model.is_trained:
                lstm_result = self.lstm_model.predict(data)
                if lstm_result:
                    predictions['lstm'] = lstm_result.get('avg_change', 0)
                    confidences['lstm'] = lstm_result.get('confidence', 50)
            
            # Random Forest prediction
            if self.random_forest_model.is_trained:
                rf_result = self.random_forest_model.predict(data)
                if rf_result:
                    predictions['random_forest'] = rf_result.get('predicted_change', 0)
                    confidences['random_forest'] = rf_result.get('confidence', 50)
            
            # XGBoost prediction (temporarily disabled)
            # if self.xgboost_model.is_trained:
            #     xgb_result = self.xgboost_model.predict(data)
            #     if xgb_result:
            #         predictions['xgboost'] = xgb_result.get('predicted_change', 0)
            #         confidences['xgboost'] = xgb_result.get('confidence', 50)
            
            # Transformer prediction
            if self.transformer_model.is_trained:
                transformer_result = self.transformer_model.predict(data)
                if transformer_result:
                    predictions['transformer'] = transformer_result.get('predicted_change', 0)
                    confidences['transformer'] = transformer_result.get('confidence', 50)
            
            if not predictions:
                logger.error("No model predictions available")
                return {}
            
            # Calculate weighted ensemble prediction
            ensemble_prediction = 0
            total_weight = 0
            
            for model_name, prediction in predictions.items():
                weight = self.weights.get(model_name, 0)
                ensemble_prediction += prediction * weight
                total_weight += weight
            
            if total_weight > 0:
                ensemble_prediction /= total_weight
            
            # Calculate ensemble confidence
            ensemble_confidence = self._calculate_ensemble_confidence(predictions, confidences)
            
            # Get model agreement
            model_agreement = self._calculate_model_agreement(predictions)
            
            return {
                'ensemble_prediction': ensemble_prediction,
                'ensemble_confidence': ensemble_confidence,
                'model_agreement': model_agreement,
                'individual_predictions': predictions,
                'individual_confidences': confidences,
                'model_type': 'ensemble',
                'prediction_days': self.prediction_days,
                'weights_used': self.weights
            }
            
        except Exception as e:
            logger.error(f"Error making ensemble prediction: {str(e)}")
            return {}
    
    def _calculate_ensemble_confidence(self, predictions: Dict, confidences: Dict) -> float:
        """Calculate ensemble confidence based on individual model confidences and agreement"""
        try:
            if not predictions or not confidences:
                return 50.0
            
            # Average confidence of individual models
            avg_confidence = np.mean(list(confidences.values()))
            
            # Model agreement factor
            agreement_factor = self._calculate_model_agreement(predictions)
            
            # Combine confidence and agreement
            ensemble_confidence = (avg_confidence * 0.7) + (agreement_factor * 0.3)
            
            return min(100, max(0, ensemble_confidence))
            
        except Exception as e:
            logger.error(f"Error calculating ensemble confidence: {str(e)}")
            return 50.0
    
    def _calculate_model_agreement(self, predictions: Dict) -> float:
        """Calculate agreement between model predictions"""
        try:
            if len(predictions) < 2:
                return 50.0
            
            # Calculate standard deviation of predictions
            pred_values = list(predictions.values())
            pred_std = np.std(pred_values)
            
            # Convert to agreement score (lower std = higher agreement)
            # Normalize to 0-100 scale
            agreement_score = max(0, 100 - (pred_std * 10))
            
            return agreement_score
            
        except Exception as e:
            logger.error(f"Error calculating model agreement: {str(e)}")
            return 50.0
    
    def optimize_weights(self, validation_data: pd.DataFrame) -> bool:
        """Optimize ensemble weights based on validation performance"""
        try:
            logger.info("Optimizing ensemble weights...")
            
            # This is a simplified optimization
            # In practice, you would use cross-validation or grid search
            
            # For now, use equal weights for models that are trained
            trained_models = []
            
            if self.lstm_model.is_trained:
                trained_models.append('lstm')
            
            if self.random_forest_model.is_trained:
                trained_models.append('random_forest')
            
            # if self.xgboost_model.is_trained:
            #     trained_models.append('xgboost')
            
            if self.transformer_model.is_trained:
                trained_models.append('transformer')
            
            if len(trained_models) == 0:
                logger.warning("No trained models available for weight optimization")
                return False
            
            # Set equal weights for trained models
            equal_weight = 1.0 / len(trained_models)
            
            for model in trained_models:
                self.weights[model] = equal_weight
            
            # Set zero weights for untrained models
            all_models = ['lstm', 'random_forest', 'xgboost', 'transformer']
            for model in all_models:
                if model not in trained_models:
                    self.weights[model] = 0.0
            
            logger.info(f"Optimized weights: {self.weights}")
            return True
            
        except Exception as e:
            logger.error(f"Error optimizing weights: {str(e)}")
            return False
    
    def get_model_summaries(self) -> Dict:
        """Get summaries of all individual models"""
        try:
            summaries = {
                'lstm': self.lstm_model.get_model_summary(),
                'random_forest': self.random_forest_model.get_model_summary(),
                # 'xgboost': self.xgboost_model.get_model_summary(),  # Temporarily disabled
                'transformer': self.transformer_model.get_model_summary()
            }
            
            return summaries
            
        except Exception as e:
            logger.error(f"Error getting model summaries: {str(e)}")
            return {}
    
    def save_ensemble(self) -> bool:
        """Save all individual models"""
        try:
            success = True
            
            # Save individual models
            if not self.lstm_model.save_model():
                success = False
            
            if not self.random_forest_model.save_model():
                success = False
            
            # if not self.xgboost_model.save_model():
            #     success = False
            
            if not self.transformer_model.save_model():
                success = False
            
            if success:
                logger.info("All ensemble models saved successfully")
            else:
                logger.warning("Some ensemble models failed to save")
            
            return success
            
        except Exception as e:
            logger.error(f"Error saving ensemble: {str(e)}")
            return False
    
    def load_ensemble(self) -> bool:
        """Load all individual models"""
        try:
            success = True
            
            # Load individual models
            if not self.lstm_model.load_model():
                success = False
            
            if not self.random_forest_model.load_model():
                success = False
            
            # if not self.xgboost_model.load_model():
            #     success = False
            
            if not self.transformer_model.load_model():
                success = False
            
            # Check if at least some models were loaded
            trained_models = sum([
                self.lstm_model.is_trained,
                self.random_forest_model.is_trained,
                # self.xgboost_model.is_trained,  # Temporarily disabled
                self.transformer_model.is_trained
            ])
            
            if trained_models >= 2:
                self.is_trained = True
                logger.info(f"Ensemble loaded with {trained_models} trained models")
                return True
            else:
                logger.warning("Insufficient models loaded successfully")
                return False
                
        except Exception as e:
            logger.error(f"Error loading ensemble: {str(e)}")
            return False 
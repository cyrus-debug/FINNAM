"""
Market Regime Detection Module
Detects current market conditions and adjusts prediction weights accordingly
"""

import yfinance as yf
import numpy as np
import pandas as pd
import logging
from typing import Dict, Optional, Tuple
from config import MARKET_REGIME_SETTINGS, REGIME_WEIGHT_ADJUSTMENTS

logger = logging.getLogger(__name__)

class MarketRegimeDetector:
    """Detects market regime and adjusts weights accordingly"""
    
    def __init__(self):
        self.regime_settings = MARKET_REGIME_SETTINGS
        self.weight_adjustments = REGIME_WEIGHT_ADJUSTMENTS
        self.cache = {}
        self.cache_duration = 3600  # 1 hour cache
        
    def detect_regime(self) -> str:
        """
        Detect current market regime based on VIX, volatility, and returns
        
        Returns:
            str: Market regime ('high_volatility', 'low_volatility', 'bearish', 'bullish', 'neutral')
        """
        try:
            # Get VIX data
            vix_data = self._get_vix_data()
            if vix_data is None:
                return 'neutral'
            
            current_vix = float(vix_data['Close'].iloc[-1].item())
            
            # Get S&P 500 data for volatility and returns
            sp500_data = self._get_sp500_data()
            if sp500_data is None:
                return 'neutral'
            
            returns = sp500_data['Close'].pct_change().dropna()
            volatility = float((returns.std() * np.sqrt(252)).item())  # Annualized volatility
            mean_return = float(returns.mean().item())
            
            # Determine regime based on thresholds
            if (current_vix > self.regime_settings['vix_thresholds']['high_volatility'] or 
                volatility > self.regime_settings['volatility_thresholds']['high_volatility']):
                regime = 'high_volatility'
            elif (current_vix < self.regime_settings['vix_thresholds']['low_volatility'] and 
                  volatility < self.regime_settings['volatility_thresholds']['low_volatility']):
                regime = 'low_volatility'
            elif mean_return < self.regime_settings['return_thresholds']['bearish']:
                regime = 'bearish'
            else:
                regime = 'bullish'
            
            logger.info(f"Detected market regime: {regime} (VIX: {current_vix:.2f}, Vol: {volatility:.3f}, Return: {mean_return:.3f})")
            return regime
            
        except Exception as e:
            logger.error(f"Error detecting market regime: {str(e)}")
            return 'neutral'
    
    def adjust_weights_for_regime(self, base_weights: Dict, regime: str) -> Dict:
        """
        Adjust weights based on market regime
        
        Args:
            base_weights: Base weights dictionary
            regime: Market regime string
            
        Returns:
            Dict: Adjusted weights
        """
        if regime not in self.weight_adjustments:
            logger.warning(f"Unknown market regime: {regime}, using base weights")
            return base_weights
        
        adjustments = self.weight_adjustments[regime]
        adjusted_weights = base_weights.copy()
        
        # Apply adjustments
        for component, adjustment in adjustments.items():
            if component in adjusted_weights:
                adjusted_weights[component] *= adjustment
        
        # Normalize weights to sum to 1.0
        total_weight = sum(adjusted_weights.values())
        for component in adjusted_weights:
            adjusted_weights[component] /= total_weight
        
        logger.info(f"Adjusted weights for {regime} regime: {adjusted_weights}")
        return adjusted_weights
    
    def get_sector_weights(self, sector: str) -> Dict:
        """
        Get sector-specific weights
        
        Args:
            sector: Sector name
            
        Returns:
            Dict: Sector-specific weights
        """
        from config import SECTOR_WEIGHTS, SECTOR_MAPPING
        
        # Map sector to standard name
        mapped_sector = SECTOR_MAPPING.get(sector.lower(), sector.lower())
        
        if mapped_sector in SECTOR_WEIGHTS:
            return SECTOR_WEIGHTS[mapped_sector].copy()
        else:
            logger.warning(f"Unknown sector: {sector}, using default weights")
            from config import DEFAULT_WEIGHTS
            return DEFAULT_WEIGHTS.copy()
    
    def get_dynamic_weights(self, sector: str, regime: str = None) -> Dict:
        """
        Get dynamic weights combining sector and market regime
        
        Args:
            sector: Sector name
            regime: Market regime (if None, will be detected automatically)
            
        Returns:
            Dict: Dynamic weights
        """
        # Get sector-specific weights
        sector_weights = self.get_sector_weights(sector)
        
        # Detect regime if not provided
        if regime is None:
            regime = self.detect_regime()
        
        # Adjust for market regime
        dynamic_weights = self.adjust_weights_for_regime(sector_weights, regime)
        
        return dynamic_weights
    
    def _get_vix_data(self) -> Optional[pd.DataFrame]:
        """Get VIX data with caching"""
        cache_key = 'vix_data'
        
        # Check cache
        if cache_key in self.cache:
            cache_time, data = self.cache[cache_key]
            if pd.Timestamp.now().timestamp() - cache_time < self.cache_duration:
                return data
        
        try:
            # Download VIX data
            vix_data = yf.download('^VIX', period='30d', progress=False)
            
            # Cache the data
            self.cache[cache_key] = (pd.Timestamp.now().timestamp(), vix_data)
            
            return vix_data
            
        except Exception as e:
            logger.error(f"Error getting VIX data: {str(e)}")
            return None
    
    def _get_sp500_data(self) -> Optional[pd.DataFrame]:
        """Get S&P 500 data with caching"""
        cache_key = 'sp500_data'
        
        # Check cache
        if cache_key in self.cache:
            cache_time, data = self.cache[cache_key]
            if pd.Timestamp.now().timestamp() - cache_time < self.cache_duration:
                return data
        
        try:
            # Download S&P 500 data
            sp500_data = yf.download('^GSPC', period='30d', progress=False)
            
            # Cache the data
            self.cache[cache_key] = (pd.Timestamp.now().timestamp(), sp500_data)
            
            return sp500_data
            
        except Exception as e:
            logger.error(f"Error getting S&P 500 data: {str(e)}")
            return None
    
    def get_market_summary(self) -> Dict:
        """
        Get comprehensive market summary
        
        Returns:
            Dict: Market summary with regime, metrics, and recommendations
        """
        try:
            regime = self.detect_regime()
            
            # Get market metrics
            vix_data = self._get_vix_data()
            sp500_data = self._get_sp500_data()
            
            summary = {
                'regime': regime,
                'timestamp': pd.Timestamp.now().isoformat(),
                'metrics': {}
            }
            
            if vix_data is not None:
                summary['metrics']['vix'] = {
                    'current': float(vix_data['Close'].iloc[-1].item()),
                    'change_1d': float(vix_data['Close'].pct_change().iloc[-1].item() * 100),
                    'avg_30d': float(vix_data['Close'].mean().item())
                }
            
            if sp500_data is not None:
                returns = sp500_data['Close'].pct_change().dropna()
                summary['metrics']['sp500'] = {
                    'current': float(sp500_data['Close'].iloc[-1].item()),
                    'change_1d': float(returns.iloc[-1].item() * 100),
                    'volatility_30d': float(returns.std().item() * np.sqrt(252)),
                    'return_30d': float(returns.mean().item() * 252)
                }
            
            # Add recommendations
            summary['recommendations'] = self._get_regime_recommendations(regime)
            
            return summary
            
        except Exception as e:
            logger.error(f"Error getting market summary: {str(e)}")
            return {'regime': 'neutral', 'error': str(e)}
    
    def _get_regime_recommendations(self, regime: str) -> Dict:
        """Get trading recommendations based on regime"""
        recommendations = {
            'high_volatility': {
                'focus': 'Technical analysis and risk management',
                'suggestions': [
                    'Use tighter stop losses',
                    'Focus on technical indicators',
                    'Reduce position sizes',
                    'Consider hedging strategies'
                ]
            },
            'low_volatility': {
                'focus': 'Fundamental analysis and long-term positions',
                'suggestions': [
                    'Look for value opportunities',
                    'Focus on fundamentals',
                    'Consider longer timeframes',
                    'Monitor for breakout opportunities'
                ]
            },
            'bearish': {
                'focus': 'Defensive positioning and value stocks',
                'suggestions': [
                    'Focus on defensive sectors',
                    'Look for oversold conditions',
                    'Consider inverse ETFs',
                    'Monitor for capitulation signals'
                ]
            },
            'bullish': {
                'focus': 'Growth stocks and momentum strategies',
                'suggestions': [
                    'Focus on growth sectors',
                    'Use momentum indicators',
                    'Consider leverage carefully',
                    'Monitor for overbought conditions'
                ]
            },
            'neutral': {
                'focus': 'Balanced approach',
                'suggestions': [
                    'Use standard analysis methods',
                    'Diversify across sectors',
                    'Monitor for regime changes',
                    'Maintain balanced portfolio'
                ]
            }
        }
        
        return recommendations.get(regime, recommendations['neutral'])

# Global instance
market_regime_detector = MarketRegimeDetector()

def detect_market_regime() -> str:
    """Convenience function to detect market regime"""
    return market_regime_detector.detect_regime()

def get_dynamic_weights(sector: str, regime: str = None) -> Dict:
    """Convenience function to get dynamic weights"""
    return market_regime_detector.get_dynamic_weights(sector, regime)

def get_market_summary() -> Dict:
    """Convenience function to get market summary"""
    return market_regime_detector.get_market_summary() 
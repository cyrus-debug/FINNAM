"""
Configuration file for Hybrid Stock Prediction System
"""

import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# API Keys Configuration
API_KEYS = {
    'alpha_vantage': os.getenv('ALPHA_VANTAGE_KEY', ''),  # Free tier available
    'fmp': os.getenv('FMP_KEY', ''),                     # $15/month
    'news_api': os.getenv('NEWS_API_KEY', ''),           # Free tier available
    'reddit_client_id': os.getenv('REDDIT_CLIENT_ID', ''),
    'reddit_client_secret': os.getenv('REDDIT_CLIENT_SECRET', ''),
    'reddit_user_agent': os.getenv('REDDIT_USER_AGENT', 'FINNAM/1.0'),
    'fred': os.getenv('FRED_KEY', ''),                   # Free tier available
    'polygon': os.getenv('POLYGON_KEY', ''),             # Free tier available
    'finnhub': os.getenv('FINNHUB_KEY', '')              # Free tier available
}

# Free data sources (no API key required)
FREE_SOURCES = {
    'yahoo_finance': True,    # Always free
    'sec_edgar': True,        # Government data, free
    'fred': True,            # Federal Reserve Economic Data
    'polygon': True,         # Free tier available
    'finnhub': True          # Free tier available
}

# Model weights for ensemble prediction
DEFAULT_WEIGHTS = {
    'technical': 0.35,
    'sentiment': 0.25,
    'fundamental': 0.20,
    'ml_ensemble': 0.15,
    'market_env': 0.05
}

# Dynamic sector-specific weights for better predictions
SECTOR_WEIGHTS = {
    'tech': {
        'technical': 0.30,
        'sentiment': 0.30,
        'fundamental': 0.20,
        'ml_ensemble': 0.15,
        'market_env': 0.05
    },
    'finance': {
        'technical': 0.25,
        'sentiment': 0.20,
        'fundamental': 0.35,
        'ml_ensemble': 0.15,
        'market_env': 0.05
    },
    'healthcare': {
        'technical': 0.20,
        'sentiment': 0.25,
        'fundamental': 0.30,
        'ml_ensemble': 0.20,
        'market_env': 0.05
    },
    'energy': {
        'technical': 0.35,
        'sentiment': 0.15,
        'fundamental': 0.25,
        'ml_ensemble': 0.20,
        'market_env': 0.05
    },
    'consumer': {
        'technical': 0.25,
        'sentiment': 0.25,
        'fundamental': 0.25,
        'ml_ensemble': 0.20,
        'market_env': 0.05
    },
    'industrial': {
        'technical': 0.30,
        'sentiment': 0.20,
        'fundamental': 0.25,
        'ml_ensemble': 0.20,
        'market_env': 0.05
    },
    'materials': {
        'technical': 0.35,
        'sentiment': 0.15,
        'fundamental': 0.25,
        'ml_ensemble': 0.20,
        'market_env': 0.05
    },
    'utilities': {
        'technical': 0.20,
        'sentiment': 0.15,
        'fundamental': 0.40,
        'ml_ensemble': 0.20,
        'market_env': 0.05
    },
    'real_estate': {
        'technical': 0.25,
        'sentiment': 0.20,
        'fundamental': 0.30,
        'ml_ensemble': 0.20,
        'market_env': 0.05
    },
    'telecom': {
        'technical': 0.25,
        'sentiment': 0.20,
        'fundamental': 0.30,
        'ml_ensemble': 0.20,
        'market_env': 0.05
    }
}

# Market regime detection settings
MARKET_REGIME_SETTINGS = {
    'vix_thresholds': {
        'low_volatility': 15,
        'high_volatility': 30
    },
    'volatility_thresholds': {
        'low_volatility': 0.15,
        'high_volatility': 0.25
    },
    'return_thresholds': {
        'bearish': -0.01
    }
}

# Market regime weight adjustments
REGIME_WEIGHT_ADJUSTMENTS = {
    'high_volatility': {
        'technical': 1.2,      # Increase technical analysis
        'sentiment': 0.8,      # Reduce sentiment (less reliable in volatility)
        'fundamental': 0.9,    # Slightly reduce fundamental
        'ml_ensemble': 1.1,    # Increase ML models
        'market_env': 1.0      # Keep market environment
    },
    'low_volatility': {
        'technical': 0.9,      # Reduce technical analysis
        'sentiment': 1.1,      # Increase sentiment
        'fundamental': 1.2,    # Increase fundamental analysis
        'ml_ensemble': 0.9,    # Reduce ML models
        'market_env': 1.0      # Keep market environment
    },
    'bearish': {
        'technical': 0.7,      # Reduce technical analysis
        'sentiment': 0.8,      # Reduce sentiment
        'fundamental': 1.3,    # Increase fundamental analysis
        'ml_ensemble': 1.1,    # Increase ML models
        'market_env': 1.2      # Increase market environment
    },
    'bullish': {
        'technical': 1.1,      # Increase technical analysis
        'sentiment': 1.2,      # Increase sentiment
        'fundamental': 0.9,    # Reduce fundamental analysis
        'ml_ensemble': 0.9,    # Reduce ML models
        'market_env': 0.8      # Reduce market environment
    }
}

# Sector mapping for common stock categories
SECTOR_MAPPING = {
    'tech': 'tech',
    'technology': 'tech',
    'finance': 'finance',
    'financial': 'finance',
    'healthcare': 'healthcare',
    'health': 'healthcare',
    'biotech': 'healthcare',
    'energy': 'energy',
    'oil': 'energy',
    'gas': 'energy',
    'consumer': 'consumer',
    'retail': 'consumer',
    'industrial': 'industrial',
    'materials': 'materials',
    'utilities': 'utilities',
    'real_estate': 'real_estate',
    'reit': 'real_estate',
    'telecom': 'telecom',
    'communications': 'telecom'
}

# Technical analysis weights
TECHNICAL_WEIGHTS = {
    'moving_averages': 0.08,
    'rsi_momentum': 0.07,
    'volume_analysis': 0.06,
    'macd_trends': 0.06,
    'support_resistance': 0.05,
    'bollinger_bands': 0.03,
    'momentum_indicators': 0.05
}

# Sentiment analysis weights
SENTIMENT_WEIGHTS = {
    'news_sentiment': 0.08,
    'social_media': 0.05,
    'analyst_ratings': 0.04,
    'options_activity': 0.04,
    'insider_trading': 0.02,
    'institutional_flow': 0.02
}

# Fundamental analysis weights
FUNDAMENTAL_WEIGHTS = {
    'earnings_data': 0.06,
    'revenue_growth': 0.04,
    'valuation_metrics': 0.04,
    'financial_health': 0.03,
    'profitability': 0.02,
    'dividend_analysis': 0.01
}

# ML ensemble weights
ML_WEIGHTS = {
    'lstm': 0.05,
    'random_forest': 0.04,
    'xgboost': 0.03,
    'transformer': 0.03
}

# Market environment weights
MARKET_WEIGHTS = {
    'sector_performance': 0.02,
    'market_correlation': 0.015,
    'vix_fear': 0.01,
    'economic_indicators': 0.005
}

# Timeframe configurations
TIMEFRAMES = {
    '1d': {'days': 1, 'confidence_multiplier': 0.8},
    '5d': {'days': 5, 'confidence_multiplier': 0.9},
    '30d': {'days': 30, 'confidence_multiplier': 1.0},
    '90d': {'days': 90, 'confidence_multiplier': 0.95},
    '180d': {'days': 180, 'confidence_multiplier': 0.9}
}

# Data collection settings
DATA_SETTINGS = {
    'historical_days': 252,  # 1 year of trading days
    'update_frequency': 900,  # 15 minutes in seconds
    'max_retries': 3,
    'timeout': 30
}

# Model paths
MODEL_PATHS = {
    'lstm': 'models/lstm_model.h5',
    'random_forest': 'models/random_forest.pkl',
    'xgboost': 'models/xgboost.pkl',
    'transformer': 'models/transformer_model.pt'
}

# Cache settings
CACHE_SETTINGS = {
    'enable_cache': True,
    'cache_duration': 3600,  # 1 hour
    'cache_dir': 'cache/'
}

# Logging configuration
LOGGING_CONFIG = {
    'level': 'INFO',
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'file': 'logs/stock_predictor.log'
} 
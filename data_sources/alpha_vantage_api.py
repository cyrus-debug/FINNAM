"""
Alpha Vantage API Wrapper
Provides technical indicators and advanced market data
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
import time
from typing import Dict, List, Optional, Tuple
from config import API_KEYS

logger = logging.getLogger(__name__)

class AlphaVantageAPI:
    """Alpha Vantage API wrapper for technical indicators"""
    
    def __init__(self, api_key: str = None):
        self.api_key = api_key or API_KEYS.get('alpha_vantage', '')
        self.base_url = "https://www.alphavantage.co/query"
        self.session = requests.Session()
        
        if not self.api_key:
            logger.warning("Alpha Vantage API key not provided. Some features will be limited.")
    
    def _make_request(self, params: Dict) -> Dict:
        """
        Make API request with rate limiting
        
        Args:
            params: Request parameters
            
        Returns:
            API response
        """
        try:
            params['apikey'] = self.api_key
            
            response = self.session.get(self.base_url, params=params, timeout=30)
            response.raise_for_status()
            
            data = response.json()
            
            # Check for API errors
            if 'Error Message' in data:
                logger.error(f"Alpha Vantage API Error: {data['Error Message']}")
                return {}
            
            if 'Note' in data:
                logger.warning(f"Alpha Vantage API Note: {data['Note']}")
                time.sleep(12)  # Rate limiting
                return self._make_request(params)
            
            return data
            
        except Exception as e:
            logger.error(f"Error making Alpha Vantage request: {str(e)}")
            return {}
    
    def get_technical_indicators(self, symbol: str, function: str = "TIME_SERIES_DAILY") -> pd.DataFrame:
        """
        Get technical indicators for a symbol
        
        Args:
            symbol: Stock symbol
            function: Technical indicator function
            
        Returns:
            DataFrame with technical indicators
        """
        try:
            params = {
                'function': function,
                'symbol': symbol,
                'outputsize': 'compact'
            }
            
            data = self._make_request(params)
            
            if not data or 'Time Series (Daily)' not in data:
                return pd.DataFrame()
            
            # Convert to DataFrame
            df = pd.DataFrame.from_dict(data['Time Series (Daily)'], orient='index')
            df.index = pd.to_datetime(df.index)
            
            # Convert string values to float
            for col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            
            # Rename columns
            df.columns = ['Open', 'High', 'Low', 'Close', 'Volume']
            
            return df.sort_index()
            
        except Exception as e:
            logger.error(f"Error getting technical indicators for {symbol}: {str(e)}")
            return pd.DataFrame()
    
    def get_rsi(self, symbol: str, time_period: int = 14, series_type: str = "close") -> pd.DataFrame:
        """
        Get RSI (Relative Strength Index)
        
        Args:
            symbol: Stock symbol
            time_period: RSI period
            series_type: Price series type
            
        Returns:
            DataFrame with RSI values
        """
        try:
            params = {
                'function': 'RSI',
                'symbol': symbol,
                'interval': 'daily',
                'time_period': time_period,
                'series_type': series_type
            }
            
            data = self._make_request(params)
            
            if not data or 'Technical Analysis: RSI' not in data:
                return pd.DataFrame()
            
            df = pd.DataFrame.from_dict(data['Technical Analysis: RSI'], orient='index')
            df.index = pd.to_datetime(df.index)
            df.columns = ['RSI']
            df['RSI'] = pd.to_numeric(df['RSI'], errors='coerce')
            
            return df.sort_index()
            
        except Exception as e:
            logger.error(f"Error getting RSI for {symbol}: {str(e)}")
            return pd.DataFrame()
    
    def get_macd(self, symbol: str, series_type: str = "close") -> pd.DataFrame:
        """
        Get MACD (Moving Average Convergence Divergence)
        
        Args:
            symbol: Stock symbol
            series_type: Price series type
            
        Returns:
            DataFrame with MACD values
        """
        try:
            params = {
                'function': 'MACD',
                'symbol': symbol,
                'interval': 'daily',
                'series_type': series_type
            }
            
            data = self._make_request(params)
            
            if not data or 'Technical Analysis: MACD' not in data:
                return pd.DataFrame()
            
            df = pd.DataFrame.from_dict(data['Technical Analysis: MACD'], orient='index')
            df.index = pd.to_datetime(df.index)
            
            # Convert string values to float
            for col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            
            return df.sort_index()
            
        except Exception as e:
            logger.error(f"Error getting MACD for {symbol}: {str(e)}")
            return pd.DataFrame()
    
    def get_bollinger_bands(self, symbol: str, time_period: int = 20, series_type: str = "close") -> pd.DataFrame:
        """
        Get Bollinger Bands
        
        Args:
            symbol: Stock symbol
            time_period: Period for calculation
            series_type: Price series type
            
        Returns:
            DataFrame with Bollinger Bands
        """
        try:
            params = {
                'function': 'BBANDS',
                'symbol': symbol,
                'interval': 'daily',
                'time_period': time_period,
                'series_type': series_type
            }
            
            data = self._make_request(params)
            
            if not data or 'Technical Analysis: BBANDS' not in data:
                return pd.DataFrame()
            
            df = pd.DataFrame.from_dict(data['Technical Analysis: BBANDS'], orient='index')
            df.index = pd.to_datetime(df.index)
            
            # Convert string values to float
            for col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            
            return df.sort_index()
            
        except Exception as e:
            logger.error(f"Error getting Bollinger Bands for {symbol}: {str(e)}")
            return pd.DataFrame()
    
    def get_stochastic(self, symbol: str, fastk_period: int = 14, slowk_period: int = 3, slowd_period: int = 3) -> pd.DataFrame:
        """
        Get Stochastic Oscillator
        
        Args:
            symbol: Stock symbol
            fastk_period: Fast %K period
            slowk_period: Slow %K period
            slowd_period: Slow %D period
            
        Returns:
            DataFrame with Stochastic values
        """
        try:
            params = {
                'function': 'STOCH',
                'symbol': symbol,
                'interval': 'daily',
                'fastkperiod': fastk_period,
                'slowkperiod': slowk_period,
                'slowdperiod': slowd_period
            }
            
            data = self._make_request(params)
            
            if not data or 'Technical Analysis: STOCH' not in data:
                return pd.DataFrame()
            
            df = pd.DataFrame.from_dict(data['Technical Analysis: STOCH'], orient='index')
            df.index = pd.to_datetime(df.index)
            
            # Convert string values to float
            for col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            
            return df.sort_index()
            
        except Exception as e:
            logger.error(f"Error getting Stochastic for {symbol}: {str(e)}")
            return pd.DataFrame()
    
    def get_company_overview(self, symbol: str) -> Dict:
        """
        Get company overview and fundamental data
        
        Args:
            symbol: Stock symbol
            
        Returns:
            Dictionary with company information
        """
        try:
            params = {
                'function': 'OVERVIEW',
                'symbol': symbol
            }
            
            data = self._make_request(params)
            
            if not data or 'Symbol' not in data:
                return {}
            
            return data
            
        except Exception as e:
            logger.error(f"Error getting company overview for {symbol}: {str(e)}")
            return {}
    
    def get_earnings_calendar(self, symbol: str) -> pd.DataFrame:
        """
        Get earnings calendar data
        
        Args:
            symbol: Stock symbol
            
        Returns:
            DataFrame with earnings data
        """
        try:
            params = {
                'function': 'EARNINGS_CALENDAR',
                'symbol': symbol,
                'horizon': '3month'
            }
            
            data = self._make_request(params)
            
            if not data:
                return pd.DataFrame()
            
            # Parse CSV-like response
            lines = data.strip().split('\n')
            if len(lines) < 2:
                return pd.DataFrame()
            
            # Parse header and data
            header = lines[0].split(',')
            data_rows = [line.split(',') for line in lines[1:]]
            
            df = pd.DataFrame(data_rows, columns=header)
            
            # Convert date column
            if 'reportDate' in df.columns:
                df['reportDate'] = pd.to_datetime(df['reportDate'], errors='coerce')
            
            return df
            
        except Exception as e:
            logger.error(f"Error getting earnings calendar for {symbol}: {str(e)}")
            return pd.DataFrame()
    
    def get_market_sentiment(self, symbol: str) -> Dict:
        """
        Get market sentiment indicators
        
        Args:
            symbol: Stock symbol
            
        Returns:
            Dictionary with sentiment data
        """
        try:
            # Get news sentiment
            params = {
                'function': 'NEWS_SENTIMENT',
                'tickers': symbol,
                'limit': 50
            }
            
            data = self._make_request(params)
            
            if not data or 'feed' not in data:
                return {}
            
            # Process news sentiment
            news_data = data['feed']
            sentiment_scores = []
            
            for news in news_data:
                if 'ticker_sentiment' in news:
                    for ticker_sentiment in news['ticker_sentiment']:
                        if ticker_sentiment['ticker'] == symbol:
                            sentiment_scores.append(float(ticker_sentiment['ticker_sentiment_score']))
            
            avg_sentiment = np.mean(sentiment_scores) if sentiment_scores else 0
            
            return {
                'symbol': symbol,
                'avg_sentiment_score': avg_sentiment,
                'sentiment_count': len(sentiment_scores),
                'timestamp': datetime.now()
            }
            
        except Exception as e:
            logger.error(f"Error getting market sentiment for {symbol}: {str(e)}")
            return {} 
"""
Financial Modeling Prep API Wrapper
Provides fundamental analysis and advanced financial data
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
from typing import Dict, List, Optional, Tuple
from config import API_KEYS

logger = logging.getLogger(__name__)

class FinancialModelingPrepAPI:
    """Financial Modeling Prep API wrapper for fundamental analysis"""
    
    def __init__(self, api_key: str = None):
        self.api_key = api_key or API_KEYS.get('fmp', '')
        self.base_url = "https://financialmodelingprep.com/api/v3"
        self.session = requests.Session()
        
        if not self.api_key:
            logger.warning("Financial Modeling Prep API key not provided. Some features will be limited.")
    
    def _make_request(self, endpoint: str, params: Dict = None) -> Dict:
        """
        Make API request
        
        Args:
            endpoint: API endpoint
            params: Request parameters
            
        Returns:
            API response
        """
        try:
            url = f"{self.base_url}/{endpoint}"
            
            if params is None:
                params = {}
            
            params['apikey'] = self.api_key
            
            response = self.session.get(url, params=params, timeout=30)
            response.raise_for_status()
            
            data = response.json()
            
            # Check for API errors
            if isinstance(data, dict) and 'Error Message' in data:
                logger.error(f"FMP API Error: {data['Error Message']}")
                return {}
            
            return data
            
        except Exception as e:
            logger.error(f"Error making FMP request: {str(e)}")
            return {}
    
    def get_company_profile(self, symbol: str) -> Dict:
        """
        Get company profile and basic information
        
        Args:
            symbol: Stock symbol
            
        Returns:
            Dictionary with company profile
        """
        try:
            endpoint = f"profile/{symbol}"
            data = self._make_request(endpoint)
            
            if not data or not isinstance(data, list) or len(data) == 0:
                return {}
            
            return data[0]
            
        except Exception as e:
            logger.error(f"Error getting company profile for {symbol}: {str(e)}")
            return {}
    
    def get_financial_statements(self, symbol: str, statement_type: str = "income-statement") -> pd.DataFrame:
        """
        Get financial statements
        
        Args:
            symbol: Stock symbol
            statement_type: Type of statement ('income-statement', 'balance-sheet-statement', 'cash-flow-statement')
            
        Returns:
            DataFrame with financial data
        """
        try:
            endpoint = f"{statement_type}/{symbol}"
            params = {'limit': 5}  # Last 5 years
            
            data = self._make_request(endpoint, params)
            
            if not data or not isinstance(data, list):
                return pd.DataFrame()
            
            df = pd.DataFrame(data)
            
            # Convert date columns
            if 'date' in df.columns:
                df['date'] = pd.to_datetime(df['date'])
            
            return df.sort_values('date', ascending=False)
            
        except Exception as e:
            logger.error(f"Error getting {statement_type} for {symbol}: {str(e)}")
            return pd.DataFrame()
    
    def get_ratios(self, symbol: str) -> pd.DataFrame:
        """
        Get financial ratios
        
        Args:
            symbol: Stock symbol
            
        Returns:
            DataFrame with financial ratios
        """
        try:
            endpoint = f"ratios/{symbol}"
            params = {'limit': 5}
            
            data = self._make_request(endpoint, params)
            
            if not data or not isinstance(data, list):
                return pd.DataFrame()
            
            df = pd.DataFrame(data)
            
            # Convert date column
            if 'date' in df.columns:
                df['date'] = pd.to_datetime(df['date'])
            
            return df.sort_values('date', ascending=False)
            
        except Exception as e:
            logger.error(f"Error getting ratios for {symbol}: {str(e)}")
            return pd.DataFrame()
    
    def get_earnings_calendar(self, symbol: str = None) -> pd.DataFrame:
        """
        Get earnings calendar
        
        Args:
            symbol: Stock symbol (optional)
            
        Returns:
            DataFrame with earnings data
        """
        try:
            endpoint = "earning_calendar"
            params = {}
            
            if symbol:
                params['symbol'] = symbol
            
            data = self._make_request(endpoint, params)
            
            if not data or not isinstance(data, list):
                return pd.DataFrame()
            
            df = pd.DataFrame(data)
            
            # Convert date columns
            if 'date' in df.columns:
                df['date'] = pd.to_datetime(df['date'])
            
            return df.sort_values('date', ascending=False)
            
        except Exception as e:
            logger.error(f"Error getting earnings calendar: {str(e)}")
            return pd.DataFrame()
    
    def get_analyst_ratings(self, symbol: str) -> pd.DataFrame:
        """
        Get analyst ratings and recommendations
        
        Args:
            symbol: Stock symbol
            
        Returns:
            DataFrame with analyst ratings
        """
        try:
            endpoint = f"analyst-ratings/{symbol}"
            params = {'limit': 20}
            
            data = self._make_request(endpoint, params)
            
            if not data or not isinstance(data, list):
                return pd.DataFrame()
            
            df = pd.DataFrame(data)
            
            # Convert date columns
            if 'date' in df.columns:
                df['date'] = pd.to_datetime(df['date'])
            
            return df.sort_values('date', ascending=False)
            
        except Exception as e:
            logger.error(f"Error getting analyst ratings for {symbol}: {str(e)}")
            return pd.DataFrame()
    
    def get_insider_trading(self, symbol: str) -> pd.DataFrame:
        """
        Get insider trading data
        
        Args:
            symbol: Stock symbol
            
        Returns:
            DataFrame with insider trading data
        """
        try:
            endpoint = f"insider-trading/{symbol}"
            params = {'limit': 50}
            
            data = self._make_request(endpoint, params)
            
            if not data or not isinstance(data, list):
                return pd.DataFrame()
            
            df = pd.DataFrame(data)
            
            # Convert date columns
            if 'filingDate' in df.columns:
                df['filingDate'] = pd.to_datetime(df['filingDate'])
            
            return df.sort_values('filingDate', ascending=False)
            
        except Exception as e:
            logger.error(f"Error getting insider trading for {symbol}: {str(e)}")
            return pd.DataFrame()
    
    def get_market_cap(self, symbol: str) -> Dict:
        """
        Get market capitalization data
        
        Args:
            symbol: Stock symbol
            
        Returns:
            Dictionary with market cap data
        """
        try:
            endpoint = f"market-capitalization/{symbol}"
            data = self._make_request(endpoint)
            
            if not data or not isinstance(data, list) or len(data) == 0:
                return {}
            
            return data[0]
            
        except Exception as e:
            logger.error(f"Error getting market cap for {symbol}: {str(e)}")
            return {}
    
    def get_dividend_history(self, symbol: str) -> pd.DataFrame:
        """
        Get dividend history
        
        Args:
            symbol: Stock symbol
            
        Returns:
            DataFrame with dividend data
        """
        try:
            endpoint = f"historical-price-full/stock_dividend/{symbol}"
            data = self._make_request(endpoint)
            
            if not data or 'historical' not in data:
                return pd.DataFrame()
            
            df = pd.DataFrame(data['historical'])
            
            # Convert date column
            if 'date' in df.columns:
                df['date'] = pd.to_datetime(df['date'])
            
            return df.sort_values('date', ascending=False)
            
        except Exception as e:
            logger.error(f"Error getting dividend history for {symbol}: {str(e)}")
            return pd.DataFrame()
    
    def get_sector_performance(self) -> pd.DataFrame:
        """
        Get sector performance data
        
        Returns:
            DataFrame with sector performance
        """
        try:
            endpoint = "sectors-performance"
            data = self._make_request(endpoint)
            
            if not data or not isinstance(data, list):
                return pd.DataFrame()
            
            df = pd.DataFrame(data)
            
            # Convert percentage columns to float
            if 'changesPercentage' in df.columns:
                df['changesPercentage'] = pd.to_numeric(df['changesPercentage'].str.replace('%', ''), errors='coerce')
            
            return df
            
        except Exception as e:
            logger.error(f"Error getting sector performance: {str(e)}")
            return pd.DataFrame()
    
    def get_economic_calendar(self) -> pd.DataFrame:
        """
        Get economic calendar data
        
        Returns:
            DataFrame with economic events
        """
        try:
            endpoint = "economic_calendar"
            data = self._make_request(endpoint)
            
            if not data or not isinstance(data, list):
                return pd.DataFrame()
            
            df = pd.DataFrame(data)
            
            # Convert date columns
            if 'date' in df.columns:
                df['date'] = pd.to_datetime(df['date'])
            
            return df.sort_values('date', ascending=False)
            
        except Exception as e:
            logger.error(f"Error getting economic calendar: {str(e)}")
            return pd.DataFrame()
    
    def get_news(self, symbol: str = None) -> pd.DataFrame:
        """
        Get financial news
        
        Args:
            symbol: Stock symbol (optional)
            
        Returns:
            DataFrame with news data
        """
        try:
            endpoint = "stock_news"
            params = {'limit': 50}
            
            if symbol:
                params['tickers'] = symbol
            
            data = self._make_request(endpoint, params)
            
            if not data or not isinstance(data, list):
                return pd.DataFrame()
            
            df = pd.DataFrame(data)
            
            # Convert date columns
            if 'publishedDate' in df.columns:
                df['publishedDate'] = pd.to_datetime(df['publishedDate'])
            
            return df.sort_values('publishedDate', ascending=False)
            
        except Exception as e:
            logger.error(f"Error getting news: {str(e)}")
            return pd.DataFrame() 
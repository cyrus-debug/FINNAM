"""
Polygon.io API Wrapper
Provides free access to financial market data
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
from typing import Dict, List, Optional, Tuple
from config import API_KEYS

logger = logging.getLogger(__name__)

class PolygonAPI:
    """Polygon.io API wrapper for financial data"""
    
    def __init__(self, api_key: str = None):
        self.api_key = api_key or API_KEYS.get('polygon', '')
        self.base_url = "https://api.polygon.io"
        self.session = requests.Session()
        
        if not self.api_key:
            logger.warning("Polygon API key not provided. Some features will be limited.")
    
    def _make_request(self, endpoint: str, params: Dict = None) -> Dict:
        """Make API request"""
        try:
            url = f"{self.base_url}/{endpoint}"
            
            if params is None:
                params = {}
            
            params['apiKey'] = self.api_key
            
            response = self.session.get(url, params=params, timeout=30)
            response.raise_for_status()
            
            return response.json()
            
        except Exception as e:
            logger.error(f"Error making Polygon request: {str(e)}")
            return {}
    
    def get_stock_data(self, symbol: str, start_date: str = None, end_date: str = None) -> pd.DataFrame:
        """
        Get historical stock data
        
        Args:
            symbol: Stock symbol
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            
        Returns:
            DataFrame with OHLCV data
        """
        try:
            if not start_date:
                start_date = (datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d')
            
            if not end_date:
                end_date = datetime.now().strftime('%Y-%m-%d')
            
            endpoint = f"v2/aggs/ticker/{symbol}/range/1/day/{start_date}/{end_date}"
            
            data = self._make_request(endpoint)
            
            if not data or 'results' not in data:
                return pd.DataFrame()
            
            df = pd.DataFrame(data['results'])
            
            # Rename columns to standard format
            column_mapping = {
                'o': 'Open',
                'h': 'High',
                'l': 'Low',
                'c': 'Close',
                'v': 'Volume',
                't': 'Date'
            }
            
            df = df.rename(columns=column_mapping)
            
            # Convert timestamp to datetime
            if 'Date' in df.columns:
                df['Date'] = pd.to_datetime(df['Date'], unit='ms')
            
            return df.sort_values('Date', ascending=False)
            
        except Exception as e:
            logger.error(f"Error getting stock data for {symbol}: {str(e)}")
            return pd.DataFrame()
    
    def get_company_profile(self, symbol: str) -> Dict:
        """
        Get company profile and basic information
        
        Args:
            symbol: Stock symbol
            
        Returns:
            Dictionary with company profile
        """
        try:
            endpoint = f"v3/reference/tickers/{symbol}"
            
            data = self._make_request(endpoint)
            
            if not data or 'results' not in data:
                return {}
            
            return data['results']
            
        except Exception as e:
            logger.error(f"Error getting company profile for {symbol}: {str(e)}")
            return {}
    
    def get_financial_statements(self, symbol: str) -> Dict:
        """
        Get financial statements
        
        Args:
            symbol: Stock symbol
            
        Returns:
            Dictionary with financial statements
        """
        try:
            endpoint = f"v2/reference/financials/{symbol}"
            
            data = self._make_request(endpoint)
            
            if not data or 'results' not in data:
                return {}
            
            return data['results']
            
        except Exception as e:
            logger.error(f"Error getting financial statements for {symbol}: {str(e)}")
            return {}
    
    def get_market_sentiment(self, symbol: str) -> Dict:
        """
        Get market sentiment data
        
        Args:
            symbol: Stock symbol
            
        Returns:
            Dictionary with sentiment data
        """
        try:
            sentiment = {
                'news_count': 0,
                'analyst_ratings': {},
                'overall_sentiment': 'neutral'
            }
            
            # Get news sentiment (available in free tier)
            try:
                news_endpoint = f"v2/reference/news"
                news_params = {
                    'ticker': symbol,
                    'limit': 10
                }
                
                news_data = self._make_request(news_endpoint, news_params)
                sentiment['news_count'] = len(news_data.get('results', []))
                
            except Exception as e:
                logger.warning(f"Could not get news data for {symbol}: {str(e)}")
            
            # Get analyst ratings (may not be available in free tier)
            try:
                ratings_endpoint = f"v3/reference/tickers/{symbol}/analysts"
                ratings_data = self._make_request(ratings_endpoint)
                
                if ratings_data and 'results' in ratings_data:
                    sentiment['analyst_ratings'] = ratings_data.get('results', {})
                else:
                    # Fallback: try to get basic analyst info from ticker details
                    ticker_details = self.get_ticker_details(symbol)
                    if ticker_details:
                        sentiment['analyst_ratings'] = {
                            'ticker': symbol,
                            'name': ticker_details.get('name', ''),
                            'market_cap': ticker_details.get('market_cap', 0)
                        }
                    
            except Exception as e:
                logger.warning(f"Could not get analyst ratings for {symbol}: {str(e)}")
                # Fallback: try to get basic analyst info from ticker details
                try:
                    ticker_details = self.get_ticker_details(symbol)
                    if ticker_details:
                        sentiment['analyst_ratings'] = {
                            'ticker': symbol,
                            'name': ticker_details.get('name', ''),
                            'market_cap': ticker_details.get('market_cap', 0)
                        }
                except:
                    pass
            
            return sentiment
            
        except Exception as e:
            logger.error(f"Error getting market sentiment for {symbol}: {str(e)}")
            return {}
    
    def get_market_status(self) -> Dict:
        """
        Get current market status
        
        Returns:
            Dictionary with market status
        """
        try:
            endpoint = "v1/marketstatus/now"
            
            data = self._make_request(endpoint)
            
            if not data:
                return {}
            
            # Handle different response formats
            if 'results' in data:
                return data['results']
            elif 'status' in data:
                return data
            else:
                return data
            
        except Exception as e:
            logger.error(f"Error getting market status: {str(e)}")
            return {}
    
    def get_ticker_details(self, symbol: str) -> Dict:
        """
        Get detailed ticker information
        
        Args:
            symbol: Stock symbol
            
        Returns:
            Dictionary with ticker details
        """
        try:
            endpoint = f"v3/reference/tickers/{symbol}"
            
            data = self._make_request(endpoint)
            
            if not data or 'results' not in data:
                return {}
            
            return data['results']
            
        except Exception as e:
            logger.error(f"Error getting ticker details for {symbol}: {str(e)}")
            return {}
    
    def get_dividends(self, symbol: str) -> pd.DataFrame:
        """
        Get dividend data for a stock
        
        Args:
            symbol: Stock symbol
            
        Returns:
            DataFrame with dividend data
        """
        try:
            endpoint = f"v3/reference/dividends"
            params = {
                'ticker': symbol,
                'limit': 50
            }
            
            data = self._make_request(endpoint, params)
            
            if not data or 'results' not in data:
                return pd.DataFrame()
            
            df = pd.DataFrame(data['results'])
            
            if not df.empty and 'pay_date' in df.columns:
                df['pay_date'] = pd.to_datetime(df['pay_date'])
            
            return df.sort_values('pay_date', ascending=False)
            
        except Exception as e:
            logger.error(f"Error getting dividends for {symbol}: {str(e)}")
            return pd.DataFrame()
    
    def get_splits(self, symbol: str) -> pd.DataFrame:
        """
        Get stock split data
        
        Args:
            symbol: Stock symbol
            
        Returns:
            DataFrame with split data
        """
        try:
            endpoint = f"v3/reference/splits"
            params = {
                'ticker': symbol,
                'limit': 50
            }
            
            data = self._make_request(endpoint, params)
            
            if not data or 'results' not in data:
                return pd.DataFrame()
            
            df = pd.DataFrame(data['results'])
            
            if not df.empty and 'execution_date' in df.columns:
                df['execution_date'] = pd.to_datetime(df['execution_date'])
            
            return df.sort_values('execution_date', ascending=False)
            
        except Exception as e:
            logger.error(f"Error getting splits for {symbol}: {str(e)}")
            return pd.DataFrame()
    
    def get_earnings(self, symbol: str) -> pd.DataFrame:
        """
        Get earnings data for a stock
        
        Args:
            symbol: Stock symbol
            
        Returns:
            DataFrame with earnings data
        """
        try:
            endpoint = f"v2/reference/financials/{symbol}"
            params = {
                'type': 'Q',
                'limit': 20
            }
            
            data = self._make_request(endpoint, params)
            
            if not data or 'results' not in data:
                return pd.DataFrame()
            
            df = pd.DataFrame(data['results'])
            
            if not df.empty:
                # Handle different date column names
                date_columns = ['period_of_report_date', 'filing_date', 'date']
                for col in date_columns:
                    if col in df.columns:
                        try:
                            df[col] = pd.to_datetime(df[col])
                            df = df.sort_values(col, ascending=False)
                            break
                        except:
                            continue
            
            return df
            
        except Exception as e:
            logger.error(f"Error getting earnings for {symbol}: {str(e)}")
            return pd.DataFrame() 
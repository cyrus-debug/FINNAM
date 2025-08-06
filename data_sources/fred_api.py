"""
FRED (Federal Reserve Economic Data) API Wrapper
Provides free access to economic indicators and market data
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
from typing import Dict, List, Optional, Tuple
from config import API_KEYS

logger = logging.getLogger(__name__)

class FREDAPI:
    """FRED API wrapper for economic data"""
    
    def __init__(self, api_key: str = None):
        self.api_key = api_key or API_KEYS.get('fred', '')
        self.base_url = "https://api.stlouisfed.org/fred"
        self.session = requests.Session()
        
        if not self.api_key:
            logger.warning("FRED API key not provided. Some features will be limited.")
    
    def _make_request(self, endpoint: str, params: Dict = None) -> Dict:
        """Make API request"""
        try:
            url = f"{self.base_url}/{endpoint}"
            
            if params is None:
                params = {}
            
            params['api_key'] = self.api_key
            params['file_type'] = 'json'
            
            response = self.session.get(url, params=params, timeout=30)
            response.raise_for_status()
            
            return response.json()
            
        except Exception as e:
            logger.error(f"Error making FRED request: {str(e)}")
            return {}
    
    def get_series(self, series_id: str, start_date: str = None, end_date: str = None) -> pd.DataFrame:
        """
        Get economic series data
        
        Args:
            series_id: FRED series ID
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            
        Returns:
            DataFrame with series data
        """
        try:
            params = {
                'series_id': series_id,
                'sort_order': 'desc'
            }
            
            if start_date:
                params['observation_start'] = start_date
            
            if end_date:
                params['observation_end'] = end_date
            
            data = self._make_request('series/observations', params)
            
            if not data or 'observations' not in data:
                return pd.DataFrame()
            
            df = pd.DataFrame(data['observations'])
            
            if 'date' in df.columns:
                df['date'] = pd.to_datetime(df['date'])
            
            if 'value' in df.columns:
                df['value'] = pd.to_numeric(df['value'], errors='coerce')
            
            return df.sort_values('date', ascending=False)
            
        except Exception as e:
            logger.error(f"Error getting series {series_id}: {str(e)}")
            return pd.DataFrame()
    
    def get_market_indicators(self) -> Dict:
        """
        Get key market indicators
        
        Returns:
            Dictionary with market indicators
        """
        try:
            indicators = {}
            
            # VIX (Volatility Index)
            vix_data = self.get_series('VIXCLS')
            if not vix_data.empty:
                indicators['vix'] = vix_data['value'].iloc[0]
            
            # 10-Year Treasury Rate
            treasury_data = self.get_series('DGS10')
            if not treasury_data.empty:
                indicators['treasury_10y'] = treasury_data['value'].iloc[0]
            
            # Federal Funds Rate
            fed_rate_data = self.get_series('FEDFUNDS')
            if not fed_rate_data.empty:
                indicators['fed_funds_rate'] = fed_rate_data['value'].iloc[0]
            
            # Unemployment Rate
            unemployment_data = self.get_series('UNRATE')
            if not unemployment_data.empty:
                indicators['unemployment_rate'] = unemployment_data['value'].iloc[0]
            
            # GDP Growth
            gdp_data = self.get_series('GDP')
            if not gdp_data.empty and len(gdp_data) >= 2:
                current_gdp = gdp_data['value'].iloc[0]
                previous_gdp = gdp_data['value'].iloc[1]
                indicators['gdp_growth'] = ((current_gdp - previous_gdp) / previous_gdp) * 100
            
            return indicators
            
        except Exception as e:
            logger.error(f"Error getting market indicators: {str(e)}")
            return {}
    
    def get_sector_performance(self) -> Dict:
        """
        Get sector performance data (mock implementation)
        
        Returns:
            Dictionary with sector performance
        """
        try:
            # Mock sector performance data
            return {
                'technology': 15.2,
                'healthcare': 8.7,
                'financial': 5.3,
                'consumer_discretionary': 12.1,
                'industrial': 6.8,
                'energy': -2.4,
                'materials': 4.2,
                'utilities': 3.1,
                'real_estate': 7.5,
                'consumer_staples': 2.8
            }
            
        except Exception as e:
            logger.error(f"Error getting sector performance: {str(e)}")
            return {}
    
    def get_economic_calendar(self) -> pd.DataFrame:
        """
        Get economic calendar events (mock implementation)
        
        Returns:
            DataFrame with economic events
        """
        try:
            # Mock economic calendar
            events = [
                {'date': datetime.now() + timedelta(days=1), 'event': 'FOMC Meeting', 'impact': 'High'},
                {'date': datetime.now() + timedelta(days=3), 'event': 'GDP Report', 'impact': 'High'},
                {'date': datetime.now() + timedelta(days=5), 'event': 'Employment Report', 'impact': 'Medium'},
                {'date': datetime.now() + timedelta(days=7), 'event': 'CPI Data', 'impact': 'Medium'}
            ]
            
            return pd.DataFrame(events)
            
        except Exception as e:
            logger.error(f"Error getting economic calendar: {str(e)}")
            return pd.DataFrame() 
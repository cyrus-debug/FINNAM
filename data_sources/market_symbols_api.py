"""
Market Symbols API
Provides dynamic access to stock market symbols by category
"""

import requests
import pandas as pd
import logging
from typing import List, Dict, Optional
from datetime import datetime, timedelta
import yfinance as yf
import time

logger = logging.getLogger(__name__)

class MarketSymbolsAPI:
    """API for fetching market symbols dynamically"""
    
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
    
    def get_stocks_by_category(self, category: str, max_stocks: int = 100, min_market_cap: float = 1e9) -> List[str]:
        """
        Get stocks by category with filtering options
        
        Args:
            category: Stock category (tech, finance, healthcare, energy, consumer, etc.)
            max_stocks: Maximum number of stocks to return
            min_market_cap: Minimum market cap in USD (default: $1B)
            
        Returns:
            List of stock symbols
        """
        try:
            if category == 'tech':
                return self._get_tech_stocks(max_stocks, min_market_cap)
            elif category == 'finance':
                return self._get_finance_stocks(max_stocks, min_market_cap)
            elif category == 'healthcare':
                return self._get_healthcare_stocks(max_stocks, min_market_cap)
            elif category == 'energy':
                return self._get_energy_stocks(max_stocks, min_market_cap)
            elif category == 'consumer':
                return self._get_consumer_stocks(max_stocks, min_market_cap)
            elif category == 'sp500':
                return self._get_sp500_stocks(max_stocks)
            elif category == 'growth':
                return self._get_growth_stocks(max_stocks, min_market_cap)
            elif category == 'value':
                return self._get_value_stocks(max_stocks, min_market_cap)
            elif category == 'penny':
                return self._get_penny_stocks(max_stocks)
            else:
                # Try to get stocks by sector using Yahoo Finance
                return self._get_stocks_by_sector(category, max_stocks, min_market_cap)
                
        except Exception as e:
            logger.error(f"Error getting stocks for category {category}: {str(e)}")
            return []
    
    def _get_tech_stocks(self, max_stocks: int, min_market_cap: float) -> List[str]:
        """Get technology stocks"""
        # Major tech companies
        tech_symbols = [
            'AAPL', 'MSFT', 'GOOGL', 'GOOG', 'AMZN', 'TSLA', 'META', 'NVDA', 'NFLX', 'AMD',
            'INTC', 'ADBE', 'CRM', 'ORCL', 'CSCO', 'IBM', 'QCOM', 'AVGO', 'TXN', 'MU',
            'AMAT', 'KLAC', 'LRCX', 'ADI', 'MCHP', 'MRVL', 'WDC', 'STX', 'HPQ', 'DELL',
            'SNOW', 'PLTR', 'ZM', 'SHOP', 'SQ', 'TWLO', 'OKTA', 'CRWD', 'ZS', 'NET',
            'DDOG', 'MDB', 'ESTC', 'SPLK', 'TEAM', 'ATVI', 'EA', 'TTWO', 'NTDOY', 'U'
        ]
        
        return self._filter_stocks_by_market_cap(tech_symbols, max_stocks, min_market_cap)
    
    def _get_finance_stocks(self, max_stocks: int, min_market_cap: float) -> List[str]:
        """Get financial stocks"""
        finance_symbols = [
            'JPM', 'BAC', 'WFC', 'GS', 'MS', 'C', 'USB', 'PNC', 'TFC', 'COF',
            'AXP', 'BLK', 'SCHW', 'CME', 'ICE', 'SPGI', 'MCO', 'CB', 'AIG', 'MET',
            'PRU', 'ALL', 'TRV', 'PGR', 'AFL', 'HIG', 'PFG', 'LNC', 'BEN', 'IVZ',
            'TROW', 'AMG', 'APO', 'KKR', 'BX', 'CG', 'ARES', 'OWL', 'JEF', 'RJF'
        ]
        
        return self._filter_stocks_by_market_cap(finance_symbols, max_stocks, min_market_cap)
    
    def _get_healthcare_stocks(self, max_stocks: int, min_market_cap: float) -> List[str]:
        """Get healthcare stocks"""
        healthcare_symbols = [
            'JNJ', 'PFE', 'UNH', 'ABBV', 'MRK', 'TMO', 'ABT', 'DHR', 'BMY', 'AMGN',
            'GILD', 'CVS', 'ANTM', 'CI', 'HUM', 'CNC', 'WBA', 'CVX', 'LLY', 'NVO',
            'NVS', 'AZN', 'GSK', 'SNY', 'RHHBY', 'PFE', 'MRK', 'ABBV', 'BMY', 'GILD',
            'REGN', 'VRTX', 'BIIB', 'ALXN', 'ILMN', 'DXCM', 'ISRG', 'IDXX', 'ALGN', 'WST'
        ]
        
        return self._filter_stocks_by_market_cap(healthcare_symbols, max_stocks, min_market_cap)
    
    def _get_energy_stocks(self, max_stocks: int, min_market_cap: float) -> List[str]:
        """Get energy stocks"""
        energy_symbols = [
            'XOM', 'CVX', 'COP', 'EOG', 'SLB', 'PSX', 'VLO', 'MPC', 'OXY', 'HAL',
            'BKR', 'KMI', 'WMB', 'OKE', 'ET', 'EPD', 'PAA', 'MMP', 'TRP', 'ENB',
            'SU', 'IMO', 'CNQ', 'CVE', 'MRO', 'DVN', 'APA', 'FANG', 'PXD', 'CXO',
            'NBL', 'CHK', 'RRC', 'SWN', 'COG', 'EQT', 'RICE', 'AR', 'PARR', 'VLO'
        ]
        
        return self._filter_stocks_by_market_cap(energy_symbols, max_stocks, min_market_cap)
    
    def _get_consumer_stocks(self, max_stocks: int, min_market_cap: float) -> List[str]:
        """Get consumer stocks"""
        consumer_symbols = [
            'KO', 'PEP', 'WMT', 'HD', 'MCD', 'SBUX', 'NKE', 'DIS', 'CMCSA', 'T',
            'VZ', 'TMUS', 'CHTR', 'COST', 'TGT', 'LOW', 'TJX', 'ROST', 'ULTA', 'LVS',
            'MGM', 'WYNN', 'MAR', 'HLT', 'AAL', 'DAL', 'UAL', 'LUV', 'JBLU', 'SAVE',
            'CCL', 'RCL', 'NCLH', 'F', 'GM', 'TM', 'HMC', 'NSANY', 'TSLA', 'NIO'
        ]
        
        return self._filter_stocks_by_market_cap(consumer_symbols, max_stocks, min_market_cap)
    
    def _get_sp500_stocks(self, max_stocks: int) -> List[str]:
        """Get S&P 500 stocks"""
        # Top S&P 500 stocks by market cap
        sp500_symbols = [
            'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA', 'BRK-B', 'UNH', 'JNJ',
            'JPM', 'V', 'PG', 'HD', 'MA', 'PFE', 'ABBV', 'BAC', 'KO', 'PEP',
            'AVGO', 'TMO', 'COST', 'WMT', 'MRK', 'ABT', 'DHR', 'VZ', 'ACN', 'LLY',
            'NFLX', 'TXN', 'NKE', 'PM', 'UNP', 'RTX', 'HON', 'QCOM', 'LOW', 'IBM',
            'AMD', 'GS', 'CAT', 'AMAT', 'SPGI', 'PLD', 'ADI', 'GE', 'MS', 'ISRG'
        ]
        
        return sp500_symbols[:max_stocks]
    
    def _get_growth_stocks(self, max_stocks: int, min_market_cap: float) -> List[str]:
        """Get growth stocks"""
        growth_symbols = [
            'TSLA', 'NVDA', 'AMD', 'NFLX', 'META', 'AMZN', 'GOOGL', 'AAPL', 'MSFT', 'ADBE',
            'CRM', 'SNOW', 'PLTR', 'ZM', 'SHOP', 'SQ', 'TWLO', 'OKTA', 'CRWD', 'ZS',
            'NET', 'DDOG', 'MDB', 'ESTC', 'SPLK', 'TEAM', 'ATVI', 'EA', 'TTWO', 'NTDOY',
            'U', 'LYFT', 'UBER', 'DASH', 'ABNB', 'RBLX', 'HOOD', 'COIN', 'RIVN', 'LCID',
            'NIO', 'XPEV', 'LI', 'BYND', 'PLTR', 'PATH', 'ASAN', 'CLOV', 'WISH', 'SNAP'
        ]
        
        return self._filter_stocks_by_market_cap(growth_symbols, max_stocks, min_market_cap)
    
    def _get_value_stocks(self, max_stocks: int, min_market_cap: float) -> List[str]:
        """Get value stocks"""
        value_symbols = [
            'BRK-B', 'JNJ', 'PG', 'KO', 'PEP', 'WMT', 'JPM', 'BAC', 'XOM', 'CVX',
            'VZ', 'T', 'IBM', 'GE', 'F', 'GM', 'CAT', 'DE', 'MMM', 'BA',
            'UNP', 'CSX', 'NSC', 'CP', 'KSU', 'RTX', 'LMT', 'GD', 'NOC', 'LHX',
            'HON', 'EMR', 'ETN', 'ITW', 'PH', 'ROK', 'DOV', 'XYL', 'FTV', 'AME'
        ]
        
        return self._filter_stocks_by_market_cap(value_symbols, max_stocks, min_market_cap)
    
    def _get_penny_stocks(self, max_stocks: int) -> List[str]:
        """Get penny stocks (under $5)"""
        penny_symbols = [
            'SNDL', 'HEXO', 'ACB', 'TLRY', 'CGC', 'APHA', 'CRON', 'OGI', 'WEED', 'HITI',
            'F', 'PLUG', 'FCEL', 'BLDP', 'HYSR', 'SUNW', 'SPWR', 'RUN', 'ENPH', 'SEDG',
            'NIO', 'XPEV', 'LI', 'BYND', 'PLTR', 'PATH', 'ASAN', 'CLOV', 'WISH', 'SNAP',
            'RIDE', 'WKHS', 'NKLA', 'HYLN', 'IDEX', 'SOLO', 'AYRO', 'CENN', 'GOEV', 'LEV'
        ]
        
        return penny_symbols[:max_stocks]
    
    def _get_stocks_by_sector(self, sector: str, max_stocks: int, min_market_cap: float) -> List[str]:
        """Get stocks by sector using Yahoo Finance"""
        try:
            # Try to get sector data from Yahoo Finance
            url = f"https://query1.finance.yahoo.com/v1/finance/screener/predefined/saved?formatted=true&lang=en-US&region=US&scrIds=all_stocks&count={max_stocks}"
            
            response = self.session.get(url, timeout=10)
            if response.status_code == 200:
                data = response.json()
                symbols = []
                
                for quote in data.get('finance', {}).get('result', [{}])[0].get('quotes', []):
                    if len(symbols) >= max_stocks:
                        break
                    
                    symbol = quote.get('symbol')
                    if symbol and self._is_valid_stock(symbol):
                        symbols.append(symbol)
                
                return symbols[:max_stocks]
            
        except Exception as e:
            logger.warning(f"Could not fetch sector data for {sector}: {str(e)}")
        
        # Fallback to a general list
        return self._get_general_stocks(max_stocks, min_market_cap)
    
    def _get_general_stocks(self, max_stocks: int, min_market_cap: float) -> List[str]:
        """Get general market stocks"""
        general_symbols = [
            'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA', 'BRK-B', 'UNH', 'JNJ',
            'JPM', 'V', 'PG', 'HD', 'MA', 'PFE', 'ABBV', 'BAC', 'KO', 'PEP',
            'AVGO', 'TMO', 'COST', 'WMT', 'MRK', 'ABT', 'DHR', 'VZ', 'ACN', 'LLY',
            'NFLX', 'TXN', 'NKE', 'PM', 'UNP', 'RTX', 'HON', 'QCOM', 'LOW', 'IBM',
            'AMD', 'GS', 'CAT', 'AMAT', 'SPGI', 'PLD', 'ADI', 'GE', 'MS', 'ISRG'
        ]
        
        return self._filter_stocks_by_market_cap(general_symbols, max_stocks, min_market_cap)
    
    def _filter_stocks_by_market_cap(self, symbols: List[str], max_stocks: int, min_market_cap: float) -> List[str]:
        """Filter stocks by market cap"""
        if min_market_cap <= 0:
            return symbols[:max_stocks]
        
        filtered_symbols = []
        
        for symbol in symbols:
            if len(filtered_symbols) >= max_stocks:
                break
            
            try:
                # Get market cap from Yahoo Finance
                ticker = yf.Ticker(symbol)
                info = ticker.info
                market_cap = info.get('marketCap', 0)
                
                if market_cap and market_cap >= min_market_cap:
                    filtered_symbols.append(symbol)
                
                # Rate limiting
                time.sleep(0.1)
                
            except Exception as e:
                logger.debug(f"Could not get market cap for {symbol}: {str(e)}")
                # Include anyway if we can't get market cap
                filtered_symbols.append(symbol)
        
        return filtered_symbols[:max_stocks]
    
    def _is_valid_stock(self, symbol: str) -> bool:
        """Check if symbol is valid"""
        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info
            
            # Check if it's a valid stock
            if info.get('regularMarketPrice') and info.get('marketCap'):
                return True
                
        except Exception:
            pass
        
        return False
    
    def get_market_overview(self) -> Dict:
        """Get market overview with major indices"""
        try:
            indices = {
                '^GSPC': 'S&P 500',
                '^DJI': 'Dow Jones',
                '^IXIC': 'NASDAQ',
                '^RUT': 'Russell 2000',
                '^VIX': 'VIX'
            }
            
            overview = {}
            
            for symbol, name in indices.items():
                try:
                    ticker = yf.Ticker(symbol)
                    info = ticker.info
                    
                    overview[name] = {
                        'symbol': symbol,
                        'price': info.get('regularMarketPrice', 0),
                        'change': info.get('regularMarketChange', 0),
                        'change_percent': info.get('regularMarketChangePercent', 0),
                        'volume': info.get('volume', 0)
                    }
                    
                except Exception as e:
                    logger.debug(f"Could not get data for {symbol}: {str(e)}")
            
            return overview
            
        except Exception as e:
            logger.error(f"Error getting market overview: {str(e)}")
            return {} 
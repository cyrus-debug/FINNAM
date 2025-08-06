"""
Hybrid Stock Prediction System
Combines multiple data sources and ML models for accurate stock predictions
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

# Import data sources
from data_sources import YahooFinanceAPI, AlphaVantageAPI, FinancialModelingPrepAPI, SentimentAPI, EnhancedSentimentAPI, SECEdgarAPI, FREDAPI, PolygonAPI

# Import ML models
from ml_models import LSTMModel, RandomForestModel
# XGBoostModel temporarily disabled due to OpenMP issues

# Import configuration
from config import (
    DEFAULT_WEIGHTS, TECHNICAL_WEIGHTS, SENTIMENT_WEIGHTS, 
    FUNDAMENTAL_WEIGHTS, ML_WEIGHTS, MARKET_WEIGHTS, TIMEFRAMES
)

# Import market regime detection
from market_regime import get_dynamic_weights, detect_market_regime, get_market_summary

logger = logging.getLogger(__name__)

@dataclass
class PredictionResult:
    """Container for prediction results"""
    symbol: str
    prediction: float  # Predicted percentage change
    confidence: float  # Confidence score (0-100)
    timeframe: str
    summary: str
    key_factors: List[str]
    technical_score: float
    sentiment_score: float
    fundamental_score: float
    ml_score: float
    market_score: float
    sentiment_summary: str  # Enhanced sentiment summary
    timestamp: datetime

class HybridStockPredictor:
    """Main hybrid stock prediction system"""
    
    def __init__(self):
        # Initialize data sources
        self.yahoo_api = YahooFinanceAPI()
        self.alpha_vantage_api = AlphaVantageAPI()
        self.fmp_api = FinancialModelingPrepAPI()  # Keep for backward compatibility
        self.sentiment_api = SentimentAPI()
        self.enhanced_sentiment_api = EnhancedSentimentAPI()
        
        # Initialize free alternatives to FMP
        self.sec_api = SECEdgarAPI()
        self.fred_api = FREDAPI()
        self.polygon_api = PolygonAPI()
        
        # Initialize ML models
        self.lstm_model = LSTMModel()
        self.random_forest_model = RandomForestModel()
        # self.xgboost_model = XGBoostModel()  # Temporarily disabled
        
        # Load pre-trained models if available
        self._load_models()
        
        # Initialize weights
        self.weights = DEFAULT_WEIGHTS.copy()
        
        logger.info("Hybrid Stock Predictor initialized successfully")
    
    def _load_models(self):
        """Load pre-trained ML models"""
        try:
            # Try to load LSTM model
            if not self.lstm_model.load_model():
                logger.info("No pre-trained LSTM model found. Will train when needed.")
            
            # Try to load Random Forest model
            if not self.random_forest_model.load_model():
                logger.info("No pre-trained Random Forest model found. Will train when needed.")
                
        except Exception as e:
            logger.error(f"Error loading models: {str(e)}")
    
    def predict(self, symbol: str, timeframe: str = '30d', weights: Dict = None, sector: str = None) -> PredictionResult:
        """
        Make a comprehensive stock prediction with dynamic weights
        
        Args:
            symbol: Stock symbol
            timeframe: Prediction timeframe
            weights: Custom weights for different components
            sector: Stock sector for dynamic weight adjustment
            
        Returns:
            PredictionResult object
        """
        try:
            logger.info(f"Making prediction for {symbol} with timeframe {timeframe}")
            
            # Get timeframe configuration
            if timeframe not in TIMEFRAMES:
                timeframe = '30d'
            
            tf_config = TIMEFRAMES[timeframe]
            
            # Collect all data
            market_data = self._collect_market_data(symbol)
            
            if market_data['stock_data'].empty:
                raise ValueError(f"No data available for {symbol}")
            
            # Determine sector if not provided
            if sector is None:
                sector = self._determine_sector(symbol, market_data)
            
            # Get dynamic weights based on sector and market regime
            if weights:
                self.weights = weights
            else:
                self.weights = get_dynamic_weights(sector)
                logger.info(f"Using dynamic weights for {sector} sector: {self.weights}")
            
            # Calculate component scores
            technical_score = self._calculate_technical_score(symbol, market_data)
            sentiment_score = self._calculate_sentiment_score(symbol, market_data)
            fundamental_score = self._calculate_fundamental_score(symbol, market_data)
            ml_score = self._calculate_ml_score(symbol, market_data)
            market_score = self._calculate_market_score(symbol, market_data)
            
            # Combine scores with dynamic weights
            final_prediction = (
                technical_score * self.weights['technical'] +
                sentiment_score * self.weights['sentiment'] +
                fundamental_score * self.weights['fundamental'] +
                ml_score * self.weights['ml_ensemble'] +
                market_score * self.weights['market_env']
            )
            
            # Calculate confidence
            confidence = self._calculate_confidence(
                technical_score, sentiment_score, fundamental_score, 
                ml_score, market_score, market_data
            )
            
            # Apply timeframe confidence multiplier
            confidence *= tf_config['confidence_multiplier']
            confidence = min(100, max(0, confidence))
            
            # Generate summary and key factors
            summary, key_factors = self._generate_summary(
                symbol, final_prediction, confidence, timeframe,
                technical_score, sentiment_score, fundamental_score,
                ml_score, market_score, market_data
            )
            
            # Get sentiment summary
            sentiment_summary = self._get_sentiment_summary(symbol, market_data)
            
            return PredictionResult(
                symbol=symbol,
                prediction=final_prediction,
                confidence=confidence,
                timeframe=timeframe,
                summary=summary,
                key_factors=key_factors,
                technical_score=technical_score,
                sentiment_score=sentiment_score,
                fundamental_score=fundamental_score,
                ml_score=ml_score,
                market_score=market_score,
                sentiment_summary=sentiment_summary,
                timestamp=datetime.now()
            )
            
        except Exception as e:
            logger.error(f"Error making prediction for {symbol}: {str(e)}")
            raise
    
    def _collect_market_data(self, symbol: str) -> Dict:
        """Collect all market data for a symbol"""
        try:
            data = {}
            
            # Get stock data from Yahoo Finance
            data['stock_data'] = self.yahoo_api.get_stock_data(symbol, period="1y")
            
            # Get real-time data
            data['real_time'] = self.yahoo_api.get_real_time_data(symbol)
            
            # Get technical indicators from Alpha Vantage
            data['rsi'] = self.alpha_vantage_api.get_rsi(symbol)
            data['macd'] = self.alpha_vantage_api.get_macd(symbol)
            data['bollinger_bands'] = self.alpha_vantage_api.get_bollinger_bands(symbol)
            
            # Get fundamental data from multiple sources (free alternatives to FMP)
            data['company_profile'] = {}
            data['ratios'] = pd.DataFrame()
            data['analyst_ratings'] = {}
            
            # Try Polygon.io first (free tier)
            try:
                data['company_profile'] = self.polygon_api.get_company_profile(symbol)
                if data['company_profile']:
                    logger.info(f"Using Polygon.io data for {symbol}")
            except:
                pass
            
            # Try SEC EDGAR (completely free)
            if not data['company_profile']:
                try:
                    data['company_profile'] = self.sec_api.get_company_profile(symbol)
                    if data['company_profile']:
                        logger.info(f"Using SEC EDGAR data for {symbol}")
                except:
                    pass
            
            # Try FMP as fallback (if API key available)
            if not data['company_profile']:
                try:
                    data['company_profile'] = self.fmp_api.get_company_profile(symbol)
                    if data['company_profile']:
                        logger.info(f"Using FMP data for {symbol}")
                except:
                    pass
            
            # Get financial ratios from SEC EDGAR
            try:
                ratios_dict = self.sec_api.get_financial_ratios(symbol)
                if ratios_dict:
                    data['ratios'] = pd.DataFrame([ratios_dict])
            except:
                pass
            
            # Get analyst ratings from Polygon.io
            try:
                sentiment_data = self.polygon_api.get_market_sentiment(symbol)
                if sentiment_data:
                    data['analyst_ratings'] = sentiment_data.get('analyst_ratings', {})
            except:
                pass
            
            # Get sentiment data
            data['sentiment'] = self.sentiment_api.get_combined_sentiment(symbol)
            
            # Get enhanced volume analysis
            try:
                volume_analysis = self.yahoo_api.get_volume_analysis(symbol)
                if volume_analysis:
                    data['volume_analysis'] = volume_analysis
                    logger.info(f"Volume analysis added for {symbol}")
            except Exception as e:
                logger.warning(f"Could not get volume analysis for {symbol}: {str(e)}")
            
            # Get enhanced momentum analysis
            try:
                momentum_analysis = self.yahoo_api.get_momentum_analysis(symbol)
                if momentum_analysis:
                    data['momentum_analysis'] = momentum_analysis
                    logger.info(f"Momentum analysis added for {symbol}")
            except Exception as e:
                logger.warning(f"Could not get momentum analysis for {symbol}: {str(e)}")
            
            return data
            
        except Exception as e:
            logger.error(f"Error collecting market data for {symbol}: {str(e)}")
            return {'stock_data': pd.DataFrame()}
    
    def _calculate_technical_score(self, symbol: str, market_data: Dict) -> float:
        """Calculate technical analysis score"""
        try:
            score = 0
            stock_data = market_data['stock_data']
            
            if stock_data.empty:
                return 0
            
            # Moving averages (8% weight)
            if 'SMA_20' in stock_data.columns and 'SMA_50' in stock_data.columns:
                current_price = stock_data['Close'].iloc[-1]
                sma_20 = stock_data['SMA_20'].iloc[-1]
                sma_50 = stock_data['SMA_50'].iloc[-1]
                
                if current_price > sma_20 > sma_50:  # Bullish alignment
                    score += TECHNICAL_WEIGHTS['moving_averages'] * 100
                elif current_price > sma_20:  # Above short-term MA
                    score += TECHNICAL_WEIGHTS['moving_averages'] * 60
                elif current_price > sma_50:  # Above long-term MA
                    score += TECHNICAL_WEIGHTS['moving_averages'] * 30
                else:  # Below both MAs
                    score += TECHNICAL_WEIGHTS['moving_averages'] * 10
            
            # RSI & Momentum (7% weight)
            if 'RSI' in stock_data.columns:
                rsi = stock_data['RSI'].iloc[-1]
                if 30 <= rsi <= 70:  # Neutral zone
                    score += TECHNICAL_WEIGHTS['rsi_momentum'] * 50
                elif rsi < 30:  # Oversold
                    score += TECHNICAL_WEIGHTS['rsi_momentum'] * 80
                elif rsi > 70:  # Overbought
                    score += TECHNICAL_WEIGHTS['rsi_momentum'] * 20
            
            # Enhanced Volume analysis (6% weight)
            volume_score = 0
            volume_indicators_count = 0
            
            # Basic volume ratio
            if 'Volume_Ratio' in stock_data.columns:
                volume_ratio = stock_data['Volume_Ratio'].iloc[-1]
                if volume_ratio > 1.5:  # High volume
                    volume_score += 80
                elif volume_ratio > 1.0:  # Above average
                    volume_score += 60
                else:  # Below average
                    volume_score += 30
                volume_indicators_count += 1
            
            # Volume momentum
            if 'Volume_Momentum' in stock_data.columns:
                volume_momentum = stock_data['Volume_Momentum'].iloc[-1]
                if volume_momentum > 0.2:  # Bullish momentum
                    volume_score += 80
                elif volume_momentum > 0:  # Slightly bullish
                    volume_score += 60
                elif volume_momentum < -0.2:  # Bearish momentum
                    volume_score += 20
                else:  # Neutral
                    volume_score += 40
                volume_indicators_count += 1
            
            # OBV trend
            if 'OBV' in stock_data.columns and len(stock_data) > 20:
                obv_trend = stock_data['OBV'].iloc[-5:].mean() - stock_data['OBV'].iloc[-20:-5].mean()
                if obv_trend > 0:  # Bullish OBV
                    volume_score += 80
                elif obv_trend < 0:  # Bearish OBV
                    volume_score += 20
                else:  # Neutral
                    volume_score += 50
                volume_indicators_count += 1
            
            # Money Flow Index
            if 'MFI' in stock_data.columns:
                mfi = stock_data['MFI'].iloc[-1]
                if 20 <= mfi <= 80:  # Neutral zone
                    volume_score += 60
                elif mfi < 20:  # Oversold
                    volume_score += 80
                elif mfi > 80:  # Overbought
                    volume_score += 20
                volume_indicators_count += 1
            
            # VWAP signal
            if 'VWAP' in stock_data.columns:
                current_price = stock_data['Close'].iloc[-1]
                vwap = stock_data['VWAP'].iloc[-1]
                if current_price > vwap:  # Above VWAP
                    volume_score += 70
                else:  # Below VWAP
                    volume_score += 30
                volume_indicators_count += 1
            
            # Volume breakout
            if 'Volume_Breakout' in stock_data.columns:
                volume_breakout = stock_data['Volume_Breakout'].iloc[-1]
                if volume_breakout:  # Volume breakout detected
                    volume_score += 90
                else:  # No breakout
                    volume_score += 50
                volume_indicators_count += 1
            
            # Calculate average volume score if we have indicators
            if volume_indicators_count > 0:
                avg_volume_score = volume_score / volume_indicators_count
                score += TECHNICAL_WEIGHTS['volume_analysis'] * avg_volume_score / 100
            else:
                # Fallback to basic volume ratio
                if 'Volume_Ratio' in stock_data.columns:
                    volume_ratio = stock_data['Volume_Ratio'].iloc[-1]
                    if volume_ratio > 1.5:
                        score += TECHNICAL_WEIGHTS['volume_analysis'] * 80
                    elif volume_ratio > 1.0:
                        score += TECHNICAL_WEIGHTS['volume_analysis'] * 60
                    else:
                        score += TECHNICAL_WEIGHTS['volume_analysis'] * 30
            
            # MACD & Trends (6% weight)
            if 'MACD' in stock_data.columns and 'MACD_Signal' in stock_data.columns:
                macd = stock_data['MACD'].iloc[-1]
                macd_signal = stock_data['MACD_Signal'].iloc[-1]
                
                if macd > macd_signal and macd > 0:  # Bullish MACD
                    score += TECHNICAL_WEIGHTS['macd_trends'] * 80
                elif macd > macd_signal:  # MACD crossover
                    score += TECHNICAL_WEIGHTS['macd_trends'] * 60
                elif macd < macd_signal:  # Bearish MACD
                    score += TECHNICAL_WEIGHTS['macd_trends'] * 20
            
            # Support/Resistance (5% weight)
            support_resistance = self.yahoo_api.get_support_resistance(symbol)
            if support_resistance:
                current_price = stock_data['Close'].iloc[-1]
                support_1 = support_resistance.get('support_1', 0)
                resistance_1 = support_resistance.get('resistance_1', float('inf'))
                
                if current_price > resistance_1:  # Above resistance
                    score += TECHNICAL_WEIGHTS['support_resistance'] * 20
                elif current_price < support_1:  # Below support
                    score += TECHNICAL_WEIGHTS['support_resistance'] * 30
                else:  # Between support and resistance
                    score += TECHNICAL_WEIGHTS['support_resistance'] * 60
            
            # Bollinger Bands (3% weight)
            if 'BB_Upper' in stock_data.columns and 'BB_Lower' in stock_data.columns:
                current_price = stock_data['Close'].iloc[-1]
                bb_upper = stock_data['BB_Upper'].iloc[-1]
                bb_lower = stock_data['BB_Lower'].iloc[-1]
                
                if current_price < bb_lower:  # Below lower band (oversold)
                    score += TECHNICAL_WEIGHTS['bollinger_bands'] * 80
                elif current_price > bb_upper:  # Above upper band (overbought)
                    score += TECHNICAL_WEIGHTS['bollinger_bands'] * 20
                else:  # Within bands
                    score += TECHNICAL_WEIGHTS['bollinger_bands'] * 50
            
            # Enhanced Momentum Indicators (5% weight)
            momentum_score = 0
            momentum_indicators_count = 0
            
            # Rate of Change analysis
            if 'ROC_10' in stock_data.columns and 'ROC_20' in stock_data.columns:
                roc_10 = stock_data['ROC_10'].iloc[-1]
                roc_20 = stock_data['ROC_20'].iloc[-1]
                
                if roc_10 > 0 and roc_20 > 0 and roc_10 > roc_20:  # Strong bullish momentum
                    momentum_score += 90
                elif roc_10 > 0 and roc_20 > 0:  # Bullish momentum
                    momentum_score += 70
                elif roc_10 < 0 and roc_20 < 0 and roc_10 < roc_20:  # Strong bearish momentum
                    momentum_score += 10
                elif roc_10 < 0 and roc_20 < 0:  # Bearish momentum
                    momentum_score += 30
                else:  # Mixed momentum
                    momentum_score += 50
                momentum_indicators_count += 1
            
            # Stochastic analysis
            if 'Stoch_K' in stock_data.columns and 'Stoch_D' in stock_data.columns:
                stoch_k = stock_data['Stoch_K'].iloc[-1]
                stoch_d = stock_data['Stoch_D'].iloc[-1]
                
                if stoch_k < 20 and stoch_d < 20:  # Oversold
                    momentum_score += 80
                elif stoch_k > 80 and stoch_d > 80:  # Overbought
                    momentum_score += 20
                elif stoch_k > stoch_d:  # Bullish crossover
                    momentum_score += 70
                else:  # Bearish crossover
                    momentum_score += 30
                momentum_indicators_count += 1
            
            # Williams %R analysis
            if 'Williams_R' in stock_data.columns:
                williams_r = stock_data['Williams_R'].iloc[-1]
                
                if williams_r < -80:  # Oversold
                    momentum_score += 80
                elif williams_r > -20:  # Overbought
                    momentum_score += 20
                elif williams_r > -50:  # Bullish
                    momentum_score += 60
                else:  # Bearish
                    momentum_score += 40
                momentum_indicators_count += 1
            
            # CCI analysis
            if 'CCI' in stock_data.columns:
                cci = stock_data['CCI'].iloc[-1]
                
                if cci < -100:  # Oversold
                    momentum_score += 80
                elif cci > 100:  # Overbought
                    momentum_score += 20
                elif cci > 0:  # Bullish
                    momentum_score += 60
                else:  # Bearish
                    momentum_score += 40
                momentum_indicators_count += 1
            
            # TRIX analysis
            if 'TRIX' in stock_data.columns and 'TRIX_Signal' in stock_data.columns:
                trix = stock_data['TRIX'].iloc[-1]
                trix_signal = stock_data['TRIX_Signal'].iloc[-1]
                
                if trix > trix_signal and trix > 0:  # Strong bullish
                    momentum_score += 90
                elif trix > trix_signal:  # Bullish crossover
                    momentum_score += 70
                elif trix < trix_signal and trix < 0:  # Strong bearish
                    momentum_score += 10
                else:  # Bearish crossover
                    momentum_score += 30
                momentum_indicators_count += 1
            
            # Momentum strength analysis
            if 'Momentum_Strength' in stock_data.columns:
                momentum_strength = stock_data['Momentum_Strength'].iloc[-1]
                
                if momentum_strength > 5:  # Strong momentum
                    momentum_score += 20
                elif momentum_strength > 2:  # Moderate momentum
                    momentum_score += 10
                else:  # Weak momentum
                    momentum_score += 0
                momentum_indicators_count += 1
            
            # Calculate average momentum score if we have indicators
            if momentum_indicators_count > 0:
                avg_momentum_score = momentum_score / momentum_indicators_count
                score += TECHNICAL_WEIGHTS['momentum_indicators'] * avg_momentum_score / 100
            else:
                # Fallback to basic ROC analysis
                if 'ROC_10' in stock_data.columns:
                    roc_10 = stock_data['ROC_10'].iloc[-1]
                    if roc_10 > 5:
                        score += TECHNICAL_WEIGHTS['momentum_indicators'] * 80
                    elif roc_10 > 0:
                        score += TECHNICAL_WEIGHTS['momentum_indicators'] * 60
                    elif roc_10 > -5:
                        score += TECHNICAL_WEIGHTS['momentum_indicators'] * 40
                    else:
                        score += TECHNICAL_WEIGHTS['momentum_indicators'] * 20
            
            return score
            
        except Exception as e:
            logger.error(f"Error calculating technical score for {symbol}: {str(e)}")
            return 50.0
    
    def _calculate_sentiment_score(self, symbol: str, market_data: Dict) -> float:
        """Calculate enhanced sentiment analysis score"""
        try:
            score = 0
            
            # Get enhanced sentiment analysis
            enhanced_sentiment = self.enhanced_sentiment_api.get_enhanced_news_sentiment(symbol)
            
            if enhanced_sentiment:
                # Enhanced news sentiment (8% weight)
                avg_sentiment = enhanced_sentiment.get('avg_sentiment', 50)
                sentiment_confidence = enhanced_sentiment.get('sentiment_confidence', 50)
                
                # Adjust score based on confidence
                adjusted_sentiment = avg_sentiment * (sentiment_confidence / 100)
                score += SENTIMENT_WEIGHTS['news_sentiment'] * adjusted_sentiment
                
                # Store enhanced sentiment data for summary
                market_data['enhanced_sentiment'] = enhanced_sentiment
            
            # Fallback to basic sentiment if enhanced fails
            else:
                sentiment_data = market_data.get('sentiment', {})
                
                # News sentiment (8% weight)
                news_sentiment = sentiment_data.get('news_sentiment', {})
                if news_sentiment:
                    avg_sentiment = news_sentiment.get('avg_sentiment', 50)
                    score += SENTIMENT_WEIGHTS['news_sentiment'] * avg_sentiment
                
                # Social media sentiment (5% weight)
                reddit_sentiment = sentiment_data.get('reddit_sentiment', {})
                if reddit_sentiment:
                    avg_sentiment = reddit_sentiment.get('avg_sentiment', 50)
                    score += SENTIMENT_WEIGHTS['social_media'] * avg_sentiment
            
            # Analyst ratings (4% weight)
            analyst_ratings = market_data.get('analyst_ratings', pd.DataFrame())
            if isinstance(analyst_ratings, pd.DataFrame) and not analyst_ratings.empty:
                # Calculate average rating score
                rating_scores = []
                for _, row in analyst_ratings.head(10).iterrows():
                    rating = row.get('rating', '').lower()
                    if 'buy' in rating or 'strong buy' in rating:
                        rating_scores.append(80)
                    elif 'hold' in rating:
                        rating_scores.append(50)
                    elif 'sell' in rating or 'strong sell' in rating:
                        rating_scores.append(20)
                
                if rating_scores:
                    avg_rating = np.mean(rating_scores)
                    score += SENTIMENT_WEIGHTS['analyst_ratings'] * avg_rating
            
            # Options activity (4% weight) - placeholder
            score += SENTIMENT_WEIGHTS['options_activity'] * 50
            
            # Insider trading (2% weight)
            try:
                insider_data = self.fmp_api.get_insider_trading(symbol)
                if isinstance(insider_data, pd.DataFrame) and not insider_data.empty:
                    # Analyze recent insider activity
                    recent_insider = insider_data.head(5)
                    buy_count = len(recent_insider[recent_insider['transactionType'] == 'P'])
                    sell_count = len(recent_insider[recent_insider['transactionType'] == 'S'])
                    
                    if buy_count > sell_count:
                        score += SENTIMENT_WEIGHTS['insider_trading'] * 70
                    elif sell_count > buy_count:
                        score += SENTIMENT_WEIGHTS['insider_trading'] * 30
                    else:
                        score += SENTIMENT_WEIGHTS['insider_trading'] * 50
            except:
                score += SENTIMENT_WEIGHTS['insider_trading'] * 50
            
            # Institutional flow (2% weight) - placeholder
            score += SENTIMENT_WEIGHTS['institutional_flow'] * 50
            
            return score
            
        except Exception as e:
            logger.error(f"Error calculating sentiment score for {symbol}: {str(e)}")
            return 50.0
    
    def _calculate_fundamental_score(self, symbol: str, market_data: Dict) -> float:
        """Calculate fundamental analysis score"""
        try:
            score = 0
            
            # Earnings data (6% weight)
            ratios = market_data.get('ratios', pd.DataFrame())
            if not ratios.empty:
                latest_ratios = ratios.iloc[0]
                
                # PE ratio analysis
                pe_ratio = latest_ratios.get('priceEarningsRatio', None)
                if pe_ratio and pe_ratio > 0:
                    if pe_ratio < 15:  # Undervalued
                        score += FUNDAMENTAL_WEIGHTS['earnings_data'] * 80
                    elif pe_ratio < 25:  # Fair value
                        score += FUNDAMENTAL_WEIGHTS['earnings_data'] * 60
                    else:  # Overvalued
                        score += FUNDAMENTAL_WEIGHTS['earnings_data'] * 30
            
            # Revenue growth (4% weight)
            if not ratios.empty:
                revenue_growth = latest_ratios.get('revenueGrowth', None)
                if revenue_growth:
                    if revenue_growth > 0.1:  # Strong growth
                        score += FUNDAMENTAL_WEIGHTS['revenue_growth'] * 80
                    elif revenue_growth > 0:  # Positive growth
                        score += FUNDAMENTAL_WEIGHTS['revenue_growth'] * 60
                    else:  # Negative growth
                        score += FUNDAMENTAL_WEIGHTS['revenue_growth'] * 20
            
            # Valuation metrics (4% weight)
            if not ratios.empty:
                # PEG ratio
                peg_ratio = latest_ratios.get('priceEarningsToGrowthRatio', None)
                if peg_ratio and peg_ratio > 0:
                    if peg_ratio < 1:  # Undervalued
                        score += FUNDAMENTAL_WEIGHTS['valuation_metrics'] * 80
                    elif peg_ratio < 1.5:  # Fair value
                        score += FUNDAMENTAL_WEIGHTS['valuation_metrics'] * 60
                    else:  # Overvalued
                        score += FUNDAMENTAL_WEIGHTS['valuation_metrics'] * 30
            
            # Financial health (3% weight)
            if not ratios.empty:
                # Debt to equity
                debt_equity = latest_ratios.get('debtEquityRatio', None)
                if debt_equity:
                    if debt_equity < 0.5:  # Low debt
                        score += FUNDAMENTAL_WEIGHTS['financial_health'] * 80
                    elif debt_equity < 1:  # Moderate debt
                        score += FUNDAMENTAL_WEIGHTS['financial_health'] * 60
                    else:  # High debt
                        score += FUNDAMENTAL_WEIGHTS['financial_health'] * 30
            
            # Profitability (2% weight)
            if not ratios.empty:
                roe = latest_ratios.get('returnOnEquity', None)
                if roe:
                    if roe > 0.15:  # High ROE
                        score += FUNDAMENTAL_WEIGHTS['profitability'] * 80
                    elif roe > 0.10:  # Good ROE
                        score += FUNDAMENTAL_WEIGHTS['profitability'] * 60
                    elif roe > 0:  # Positive ROE
                        score += FUNDAMENTAL_WEIGHTS['profitability'] * 40
                    else:  # Negative ROE
                        score += FUNDAMENTAL_WEIGHTS['profitability'] * 20
            
            # Dividend analysis (1% weight)
            if not ratios.empty:
                dividend_yield = latest_ratios.get('dividendYield', None)
                if dividend_yield and dividend_yield > 0:
                    if dividend_yield > 0.04:  # High yield
                        score += FUNDAMENTAL_WEIGHTS['dividend_analysis'] * 80
                    elif dividend_yield > 0.02:  # Good yield
                        score += FUNDAMENTAL_WEIGHTS['dividend_analysis'] * 60
                    else:  # Low yield
                        score += FUNDAMENTAL_WEIGHTS['dividend_analysis'] * 40
            
            return score
            
        except Exception as e:
            logger.error(f"Error calculating fundamental score for {symbol}: {str(e)}")
            return 50.0
    
    def _calculate_ml_score(self, symbol: str, market_data: Dict) -> float:
        """Calculate machine learning ensemble score"""
        try:
            score = 0
            stock_data = market_data['stock_data']
            
            if stock_data.empty:
                return 50.0
            
            # LSTM predictions (5% weight)
            if self.lstm_model.is_trained:
                lstm_prediction = self.lstm_model.predict(stock_data)
                if lstm_prediction:
                    avg_change = lstm_prediction.get('avg_change', 0)
                    # Convert percentage change to score (0-100)
                    lstm_score = 50 + (avg_change * 2)  # Scale factor
                    lstm_score = max(0, min(100, lstm_score))
                    score += ML_WEIGHTS['lstm'] * lstm_score
            else:
                # Train LSTM model if not trained
                if self.lstm_model.train(stock_data):
                    lstm_prediction = self.lstm_model.predict(stock_data)
                    if lstm_prediction:
                        avg_change = lstm_prediction.get('avg_change', 0)
                        lstm_score = 50 + (avg_change * 2)
                        lstm_score = max(0, min(100, lstm_score))
                        score += ML_WEIGHTS['lstm'] * lstm_score
            
            # Random Forest predictions (4% weight)
            if self.random_forest_model.is_trained:
                rf_prediction = self.random_forest_model.predict(stock_data)
                if rf_prediction:
                    predicted_change = rf_prediction.get('predicted_change', 0)
                    rf_score = 50 + (predicted_change * 2)
                    rf_score = max(0, min(100, rf_score))
                    score += ML_WEIGHTS['random_forest'] * rf_score
            else:
                # Train Random Forest model if not trained
                if self.random_forest_model.train(stock_data):
                    rf_prediction = self.random_forest_model.predict(stock_data)
                    if rf_prediction:
                        predicted_change = rf_prediction.get('predicted_change', 0)
                        rf_score = 50 + (predicted_change * 2)
                        rf_score = max(0, min(100, rf_score))
                        score += ML_WEIGHTS['random_forest'] * rf_score
            
            # XGBoost placeholder (3% weight) - temporarily disabled
            # score += ML_WEIGHTS['xgboost'] * 50
            
            # Transformer placeholder (3% weight)
            score += ML_WEIGHTS['transformer'] * 50
            
            return score
            
        except Exception as e:
            logger.error(f"Error calculating ML score for {symbol}: {str(e)}")
            return 50.0
    
    def _calculate_market_score(self, symbol: str, market_data: Dict) -> float:
        """Calculate market environment score using free alternatives"""
        try:
            score = 0
            
            # Sector performance (2% weight) - using FRED data
            try:
                sector_performance = self.fred_api.get_sector_performance()
                if sector_performance:
                    # Find the sector of the stock
                    company_profile = market_data.get('company_profile', {})
                    sector = company_profile.get('sector', 'technology')  # Default to tech
                    
                    sector_change = sector_performance.get(sector.lower(), 0)
                    if sector_change > 0:
                        score += MARKET_WEIGHTS['sector_performance'] * 70
                    else:
                        score += MARKET_WEIGHTS['sector_performance'] * 30
            except:
                # Fallback to FMP if available
                try:
                    sector_performance = self.fmp_api.get_sector_performance()
                    if not sector_performance.empty:
                        company_profile = market_data.get('company_profile', {})
                        sector = company_profile.get('sector', '')
                        
                        if sector:
                            sector_data = sector_performance[sector_performance['sector'] == sector]
                            if not sector_data.empty:
                                sector_change = sector_data.iloc[0].get('changesPercentage', 0)
                                if sector_change > 0:
                                    score += MARKET_WEIGHTS['sector_performance'] * 70
                                else:
                                    score += MARKET_WEIGHTS['sector_performance'] * 30
                except:
                    pass
            
            # Market correlation (1.5% weight)
            real_time = market_data.get('real_time', {})
            beta = real_time.get('beta', 1.0)
            if beta < 0.8:  # Low beta (defensive)
                score += MARKET_WEIGHTS['market_correlation'] * 60
            elif beta > 1.2:  # High beta (aggressive)
                score += MARKET_WEIGHTS['market_correlation'] * 40
            else:  # Market beta
                score += MARKET_WEIGHTS['market_correlation'] * 50
            
            # VIX/Fear index (1% weight) - using FRED data
            try:
                market_indicators = self.fred_api.get_market_indicators()
                vix = market_indicators.get('vix', 20)
                
                if vix < 15:  # Low volatility (bullish)
                    score += MARKET_WEIGHTS['vix_fear'] * 80
                elif vix < 25:  # Normal volatility
                    score += MARKET_WEIGHTS['vix_fear'] * 60
                else:  # High volatility (bearish)
                    score += MARKET_WEIGHTS['vix_fear'] * 30
            except:
                score += MARKET_WEIGHTS['vix_fear'] * 50
            
            # Economic indicators (0.5% weight) - using FRED data
            try:
                market_indicators = self.fred_api.get_market_indicators()
                gdp_growth = market_indicators.get('gdp_growth', 0)
                unemployment = market_indicators.get('unemployment_rate', 5)
                
                if gdp_growth > 2 and unemployment < 5:  # Strong economy
                    score += MARKET_WEIGHTS['economic_indicators'] * 80
                elif gdp_growth > 0:  # Growing economy
                    score += MARKET_WEIGHTS['economic_indicators'] * 60
                else:  # Weak economy
                    score += MARKET_WEIGHTS['economic_indicators'] * 30
            except:
                score += MARKET_WEIGHTS['economic_indicators'] * 50
            
            return score
            
        except Exception as e:
            logger.error(f"Error calculating market score for {symbol}: {str(e)}")
            return 50.0
    
    def _calculate_confidence(self, technical_score: float, sentiment_score: float,
                            fundamental_score: float, ml_score: float, market_score: float,
                            market_data: Dict) -> float:
        """Calculate overall prediction confidence"""
        try:
            confidence = 0
            
            # Base confidence from data availability
            if not market_data['stock_data'].empty:
                confidence += 20
            
            if market_data.get('sentiment'):
                confidence += 15
            
            if not market_data.get('ratios', pd.DataFrame()).empty:
                confidence += 15
            
            # Confidence from score consistency
            scores = [technical_score, sentiment_score, fundamental_score, ml_score, market_score]
            score_std = np.std(scores)
            
            if score_std < 10:  # High consistency
                confidence += 25
            elif score_std < 20:  # Medium consistency
                confidence += 15
            else:  # Low consistency
                confidence += 5
            
            # Confidence from data quality
            stock_data = market_data['stock_data']
            if len(stock_data) >= 252:  # Full year of data
                confidence += 15
            
            if not stock_data['Close'].isnull().any():
                confidence += 10
            
            return min(100, confidence)
            
        except Exception as e:
            logger.error(f"Error calculating confidence: {str(e)}")
            return 50.0
    
    def _generate_summary(self, symbol: str, prediction: float, confidence: float,
                         timeframe: str, technical_score: float, sentiment_score: float,
                         fundamental_score: float, ml_score: float, market_score: float, market_data: Dict = None) -> Tuple[str, List[str]]:
        """Generate human-readable summary and key factors"""
        try:
            # Determine prediction direction
            if prediction > 2:
                direction = "strong bullish"
                action = "BUY"
            elif prediction > 0.5:
                direction = "bullish"
                action = "BUY"
            elif prediction < -2:
                direction = "strong bearish"
                action = "SELL"
            elif prediction < -0.5:
                direction = "bearish"
                action = "SELL"
            else:
                direction = "neutral"
                action = "HOLD"
            
            # Generate summary
            summary = f"{symbol} shows {direction} signals with {confidence:.1f}% confidence. "
            summary += f"Predicted {timeframe} change: {prediction:+.2f}%. "
            summary += f"Recommendation: {action}."
            
            # Identify key factors
            key_factors = []
            
            if technical_score > 70:
                key_factors.append("Strong technical indicators")
            elif technical_score < 30:
                key_factors.append("Weak technical indicators")
            
            if sentiment_score > 70:
                key_factors.append("Positive market sentiment")
            elif sentiment_score < 30:
                key_factors.append("Negative market sentiment")
            
            if fundamental_score > 70:
                key_factors.append("Strong fundamentals")
            elif fundamental_score < 30:
                key_factors.append("Weak fundamentals")
            
            if ml_score > 70:
                key_factors.append("ML models bullish")
            elif ml_score < 30:
                key_factors.append("ML models bearish")
            
            if market_score > 70:
                key_factors.append("Favorable market environment")
            elif market_score < 30:
                key_factors.append("Unfavorable market environment")
            
            # Add volume analysis insights
            if market_data:
                volume_analysis = market_data.get('volume_analysis', {})
                if volume_analysis:
                    volume_signals = volume_analysis.get('volume_signals', {})
                    volume_score = volume_signals.get('volume_score', 0)
                    
                    if volume_score > 0.7:
                        key_factors.append("Strong volume signals")
                    elif volume_score < 0.3:
                        key_factors.append("Weak volume signals")
                    
                    # Add volume summary to key factors
                    volume_summary = volume_analysis.get('volume_summary', '')
                    if volume_summary:
                        key_factors.append(f"Volume: {volume_summary.split(' | ')[0] if ' | ' in volume_summary else volume_summary}")
                
                # Add momentum analysis insights
                momentum_analysis = market_data.get('momentum_analysis', {})
                if momentum_analysis:
                    momentum_signals = momentum_analysis.get('momentum_signals', {})
                    momentum_score = momentum_signals.get('momentum_score', 0)
                    
                    if momentum_score > 0.7:
                        key_factors.append("Strong momentum signals")
                    elif momentum_score < 0.3:
                        key_factors.append("Weak momentum signals")
                    
                    # Add momentum summary to key factors
                    momentum_summary = momentum_analysis.get('momentum_summary', '')
                    if momentum_summary:
                        key_factors.append(f"Momentum: {momentum_summary.split(' | ')[0] if ' | ' in momentum_summary else momentum_summary}")
            
            return summary, key_factors
            
        except Exception as e:
            logger.error(f"Error generating summary: {str(e)}")
            return f"Prediction for {symbol}: {prediction:+.2f}% change with {confidence:.1f}% confidence.", []
    
    def _get_sentiment_summary(self, symbol: str, market_data: Dict) -> str:
        """Get enhanced sentiment summary with actionable insights for the stock"""
        try:
            # Check if we have enhanced sentiment data
            enhanced_sentiment = market_data.get('enhanced_sentiment', {})
            
            if enhanced_sentiment and enhanced_sentiment.get('sentiment_summary'):
                base_summary = enhanced_sentiment['sentiment_summary']
                insights = self._generate_sentiment_insights(enhanced_sentiment, symbol)
                return f"{base_summary}\n\n🎯 DECISION INSIGHTS:\n{insights}"
            
            # Fallback to basic sentiment summary with insights
            sentiment_data = market_data.get('sentiment', {})
            if sentiment_data:
                news_sentiment = sentiment_data.get('news_sentiment', {})
                reddit_sentiment = sentiment_data.get('reddit_sentiment', {})
                
                summary_parts = []
                
                if news_sentiment:
                    avg_sentiment = news_sentiment.get('avg_sentiment', 50)
                    articles_count = news_sentiment.get('articles_analyzed', 0)
                    summary_parts.append(f"News sentiment: {avg_sentiment:.1f}/100 ({articles_count} articles)")
                
                if reddit_sentiment:
                    avg_sentiment = reddit_sentiment.get('avg_sentiment', 50)
                    posts_count = reddit_sentiment.get('posts_analyzed', 0)
                    summary_parts.append(f"Social sentiment: {avg_sentiment:.1f}/100 ({posts_count} posts)")
                
                if summary_parts:
                    base_summary = ". ".join(summary_parts) + "."
                    insights = self._generate_sentiment_insights(sentiment_data, symbol)
                    return f"{base_summary}\n\n🎯 DECISION INSIGHTS:\n{insights}"
            
            # Generate insights even with limited data
            insights = self._generate_sentiment_insights({}, symbol)
            return f"Sentiment analysis not available.\n\n🎯 DECISION INSIGHTS:\n{insights}"
            
        except Exception as e:
            logger.error(f"Error getting sentiment summary for {symbol}: {str(e)}")
            insights = self._generate_sentiment_insights({}, symbol)
            return f"Sentiment analysis error.\n\n🎯 DECISION INSIGHTS:\n{insights}"
    
    def _generate_sentiment_insights(self, sentiment_data: Dict, symbol: str) -> str:
        """Generate three specific actionable insights from sentiment data"""
        try:
            insights = []
            
            # Check if this is enhanced sentiment data (has avg_sentiment directly)
            if 'avg_sentiment' in sentiment_data and 'articles_analyzed' in sentiment_data:
                # Enhanced sentiment data structure
                avg_sentiment = sentiment_data.get('avg_sentiment', 50)
                articles_count = sentiment_data.get('articles_analyzed', 0)
                sentiment_confidence = sentiment_data.get('sentiment_confidence', 50)
                
                # Insight 1: Overall Sentiment Trend
                if avg_sentiment > 65:
                    insights.append(f"📈 POSITIVE MOMENTUM: News sentiment is bullish ({avg_sentiment:.1f}/100), suggesting strong market confidence in {symbol}")
                elif avg_sentiment > 55:
                    insights.append(f"📊 NEUTRAL TO POSITIVE: News sentiment is slightly positive ({avg_sentiment:.1f}/100) - monitor for trend confirmation")
                elif avg_sentiment < 35:
                    insights.append(f"📉 CAUTION: News sentiment is bearish ({avg_sentiment:.1f}/100) - consider waiting for sentiment improvement")
                else:
                    insights.append(f"📊 NEUTRAL: News sentiment is balanced ({avg_sentiment:.1f}/100) - focus on technical indicators")
                
                # Insight 2: Sentiment Confidence
                if sentiment_confidence > 70:
                    insights.append("🎯 HIGH CONFIDENCE: Sentiment analysis is reliable with strong data quality")
                elif sentiment_confidence > 50:
                    insights.append("📊 MODERATE CONFIDENCE: Sentiment analysis is reasonably reliable")
                else:
                    insights.append("⚠️ LOW CONFIDENCE: Sentiment analysis may not be fully reliable - verify with other sources")
                
                # Insight 3: Media Coverage
                if articles_count > 30:
                    insights.append("📰 HIGH MEDIA COVERAGE: Extensive news coverage - sentiment reflects institutional attention")
                elif articles_count > 10:
                    insights.append("📰 MODERATE COVERAGE: Decent media attention - sentiment is meaningful")
                elif articles_count > 0:
                    insights.append("📰 LOW COVERAGE: Limited news coverage - sentiment may not be comprehensive")
                else:
                    insights.append("📰 NO COVERAGE: No recent news articles found - rely on technical and fundamental analysis")
            
            else:
                # Legacy sentiment data structure
                news_sentiment = sentiment_data.get('news_sentiment', {})
                reddit_sentiment = sentiment_data.get('reddit_sentiment', {})
                
                if news_sentiment and reddit_sentiment:
                    news_avg = news_sentiment.get('avg_sentiment', 50)
                    reddit_avg = reddit_sentiment.get('avg_sentiment', 50)
                    overall_avg = (news_avg + reddit_avg) / 2
                    
                    if overall_avg > 65:
                        insights.append(f"📈 POSITIVE MOMENTUM: Both news and social sentiment are bullish, suggesting strong market confidence in {symbol}")
                    elif overall_avg > 50:
                        insights.append("📊 NEUTRAL TO POSITIVE: Mixed sentiment with slight positive bias - monitor for trend confirmation")
                    else:
                        insights.append("📉 CAUTION: Sentiment is bearish across both news and social media - consider waiting for sentiment improvement")
                
                elif news_sentiment:
                    news_avg = news_sentiment.get('avg_sentiment', 50)
                    if news_avg > 60:
                        insights.append("📰 NEWS POSITIVE: Media sentiment is favorable - good for short-term momentum")
                    elif news_avg < 40:
                        insights.append("📰 NEWS NEGATIVE: Media coverage is bearish - wait for sentiment shift")
                    else:
                        insights.append("📰 NEWS NEUTRAL: Media sentiment is balanced - focus on technical indicators")
                
                elif reddit_sentiment:
                    reddit_avg = reddit_sentiment.get('avg_sentiment', 50)
                    if reddit_avg > 60:
                        insights.append("💬 SOCIAL BULLISH: Retail investor sentiment is positive - good for momentum trading")
                    elif reddit_avg < 40:
                        insights.append("💬 SOCIAL BEARISH: Retail sentiment is negative - contrarian opportunity if fundamentals are strong")
                    else:
                        insights.append("💬 SOCIAL MIXED: Retail sentiment is neutral - focus on institutional flows")
                
                # Insight 2: Sentiment Consistency
                if news_sentiment and reddit_sentiment:
                    news_avg = news_sentiment.get('avg_sentiment', 50)
                    reddit_avg = reddit_sentiment.get('avg_sentiment', 50)
                    sentiment_diff = abs(news_avg - reddit_avg)
                    
                    if sentiment_diff < 10:
                        insights.append("🎯 CONSENSUS: News and social sentiment align - higher confidence in prediction")
                    elif sentiment_diff > 20:
                        insights.append("⚠️ DIVERGENCE: News and social sentiment differ significantly - increased volatility expected")
                    else:
                        insights.append("📊 MODERATE ALIGNMENT: Some divergence between news and social sentiment - monitor both sources")
                
                # Insight 3: Volume and Engagement
                if reddit_sentiment:
                    posts_count = reddit_sentiment.get('posts_analyzed', 0)
                    if posts_count > 50:
                        insights.append("🔥 HIGH ENGAGEMENT: Strong social media discussion - sentiment likely reflects broader market view")
                    elif posts_count > 20:
                        insights.append("📱 MODERATE ENGAGEMENT: Decent social media activity - sentiment is relevant but not overwhelming")
                    else:
                        insights.append("📱 LOW ENGAGEMENT: Limited social media discussion - sentiment may not be representative")
                
                if news_sentiment:
                    articles_count = news_sentiment.get('articles_analyzed', 0)
                    if articles_count > 30:
                        insights.append("📰 HIGH MEDIA COVERAGE: Extensive news coverage - sentiment reflects institutional attention")
                    elif articles_count > 10:
                        insights.append("📰 MODERATE COVERAGE: Decent media attention - sentiment is meaningful")
                    else:
                        insights.append("📰 LOW COVERAGE: Limited news coverage - sentiment may not be comprehensive")
            
            # If we don't have enough insights, add general ones
            while len(insights) < 3:
                if len(insights) == 0:
                    insights.append("🔍 LIMITED DATA: Insufficient sentiment data - rely more on technical and fundamental analysis")
                elif len(insights) == 1:
                    insights.append("📊 MONITOR CLOSELY: Watch for sentiment changes in news and social media")
                else:
                    insights.append("⚖️ BALANCED APPROACH: Consider sentiment as one factor among technical and fundamental indicators")
            
            return "\n".join([f"   • {insight}" for insight in insights[:3]])
            
        except Exception as e:
            logger.error(f"Error generating sentiment insights: {str(e)}")
            return "   • 🔍 Sentiment analysis unavailable - focus on technical and fundamental factors\n   • 📊 Monitor news and social media for sentiment shifts\n   • ⚖️ Use balanced approach with multiple data sources"
    
    def _determine_sector(self, symbol: str, market_data: Dict) -> str:
        """Determine the sector of a stock based on available data"""
        try:
            # Try to get sector from company profile
            company_profile = market_data.get('company_profile', {})
            sector = company_profile.get('sector', '').lower()
            
            if sector:
                # Map common sector names to our standard sectors
                from config import SECTOR_MAPPING
                mapped_sector = SECTOR_MAPPING.get(sector, sector)
                if mapped_sector in ['tech', 'finance', 'healthcare', 'energy', 'consumer', 'industrial', 'materials', 'utilities', 'real_estate', 'telecom']:
                    return mapped_sector
            
            # Try to get sector from Yahoo Finance info
            try:
                stock_info = self.yahoo_api.get_stock_info(symbol)
                if stock_info and 'sector' in stock_info:
                    sector = stock_info['sector'].lower()
                    from config import SECTOR_MAPPING
                    mapped_sector = SECTOR_MAPPING.get(sector, sector)
                    if mapped_sector in ['tech', 'finance', 'healthcare', 'energy', 'consumer', 'industrial', 'materials', 'utilities', 'real_estate', 'telecom']:
                        return mapped_sector
            except:
                pass
            
            # Fallback: try to determine sector from symbol patterns
            symbol_upper = symbol.upper()
            
            # Tech companies
            if any(tech in symbol_upper for tech in ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'NVDA', 'META', 'NFLX', 'ADBE', 'CRM']):
                return 'tech'
            
            # Financial companies
            if any(fin in symbol_upper for fin in ['JPM', 'BAC', 'WFC', 'GS', 'MS', 'C', 'AXP', 'V', 'MA', 'BLK']):
                return 'finance'
            
            # Healthcare companies
            if any(health in symbol_upper for health in ['JNJ', 'PFE', 'UNH', 'ABBV', 'MRK', 'TMO', 'ABT', 'DHR', 'BMY', 'AMGN']):
                return 'healthcare'
            
            # Energy companies
            if any(energy in symbol_upper for energy in ['XOM', 'CVX', 'COP', 'EOG', 'SLB', 'PSX', 'VLO', 'MPC', 'OXY', 'HAL']):
                return 'energy'
            
            # Consumer companies
            if any(consumer in symbol_upper for consumer in ['PG', 'KO', 'PEP', 'WMT', 'HD', 'MCD', 'DIS', 'NKE', 'SBUX', 'COST']):
                return 'consumer'
            
            # Default to tech for unknown sectors
            logger.info(f"Could not determine sector for {symbol}, defaulting to tech")
            return 'tech'
            
        except Exception as e:
            logger.error(f"Error determining sector for {symbol}: {str(e)}")
            return 'tech'  # Default fallback
    
    def batch_predict(self, symbols: List[str], timeframe: str = '30d') -> Dict[str, PredictionResult]:
        """Make predictions for multiple symbols"""
        try:
            results = {}
            
            for symbol in symbols:
                try:
                    result = self.predict(symbol, timeframe)
                    results[symbol] = result
                except Exception as e:
                    logger.error(f"Error predicting {symbol}: {str(e)}")
                    continue
            
            return results
            
        except Exception as e:
            logger.error(f"Error in batch prediction: {str(e)}")
            return {} 
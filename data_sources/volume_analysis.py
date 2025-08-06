"""
Volume Analysis Module
Advanced volume-based technical indicators for stock prediction
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class VolumeAnalysis:
    """Advanced volume analysis for stock prediction"""
    
    def __init__(self):
        self.volume_indicators = {}
    
    def calculate_all_volume_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate all volume-based indicators
        
        Args:
            data: OHLCV DataFrame
            
        Returns:
            DataFrame with volume indicators added
        """
        try:
            if data.empty or 'Volume' not in data.columns:
                logger.warning("No volume data available")
                return data
            
            # Basic volume indicators
            data = self._add_basic_volume_indicators(data)
            
            # Advanced volume indicators
            data = self._add_advanced_volume_indicators(data)
            
            # Volume price analysis
            data = self._add_volume_price_indicators(data)
            
            # Volume momentum indicators
            data = self._add_volume_momentum_indicators(data)
            
            return data
            
        except Exception as e:
            logger.error(f"Error calculating volume indicators: {str(e)}")
            return data
    
    def _add_basic_volume_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add basic volume indicators"""
        try:
            # Volume moving averages
            data['Volume_SMA_10'] = data['Volume'].rolling(window=10).mean()
            data['Volume_SMA_20'] = data['Volume'].rolling(window=20).mean()
            data['Volume_SMA_50'] = data['Volume'].rolling(window=50).mean()
            
            # Volume ratio (current volume vs average)
            data['Volume_Ratio'] = data['Volume'] / data['Volume_SMA_20']
            
            # Volume change
            data['Volume_Change'] = data['Volume'].pct_change()
            
            # Volume trend
            data['Volume_Trend'] = data['Volume'].rolling(window=5).mean().pct_change()
            
            return data
            
        except Exception as e:
            logger.error(f"Error adding basic volume indicators: {str(e)}")
            return data
    
    def _add_advanced_volume_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add advanced volume indicators"""
        try:
            # On-Balance Volume (OBV)
            data['OBV'] = self._calculate_obv(data['Close'], data['Volume'])
            
            # Volume Weighted Average Price (VWAP)
            data['VWAP'] = self._calculate_vwap(data)
            
            # Accumulation/Distribution Line
            data['ADL'] = self._calculate_adl(data)
            
            # Money Flow Index
            data['MFI'] = self._calculate_mfi(data)
            
            # Volume Rate of Change
            data['Volume_ROC'] = self._calculate_volume_roc(data['Volume'])
            
            # Chaikin Money Flow
            data['CMF'] = self._calculate_cmf(data)
            
            return data
            
        except Exception as e:
            logger.error(f"Error adding advanced volume indicators: {str(e)}")
            return data
    
    def _add_volume_price_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add volume-price relationship indicators"""
        try:
            # Volume Price Trend (VPT)
            data['VPT'] = self._calculate_vpt(data)
            
            # Price Volume Trend
            data['PVT'] = self._calculate_pvt(data)
            
            # Volume Weighted RSI
            data['VW_RSI'] = self._calculate_vw_rsi(data)
            
            # Volume Weighted MACD
            data['VW_MACD'] = self._calculate_vw_macd(data)
            
            # Volume Breakout Indicator
            data['Volume_Breakout'] = self._calculate_volume_breakout(data)
            
            return data
            
        except Exception as e:
            logger.error(f"Error adding volume-price indicators: {str(e)}")
            return data
    
    def _add_volume_momentum_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add volume momentum indicators"""
        try:
            # Volume Momentum
            data['Volume_Momentum'] = self._calculate_volume_momentum(data)
            
            # Volume Force Index
            data['Volume_Force'] = self._calculate_volume_force(data)
            
            # Volume Oscillator
            data['Volume_Oscillator'] = self._calculate_volume_oscillator(data)
            
            # Volume Trend Strength
            data['Volume_Trend_Strength'] = self._calculate_volume_trend_strength(data)
            
            return data
            
        except Exception as e:
            logger.error(f"Error adding volume momentum indicators: {str(e)}")
            return data
    
    def _calculate_obv(self, close: pd.Series, volume: pd.Series) -> pd.Series:
        """Calculate On-Balance Volume"""
        obv = pd.Series(index=close.index, dtype=float)
        obv.iloc[0] = volume.iloc[0]
        
        for i in range(1, len(close)):
            if close.iloc[i] > close.iloc[i-1]:
                obv.iloc[i] = obv.iloc[i-1] + volume.iloc[i]
            elif close.iloc[i] < close.iloc[i-1]:
                obv.iloc[i] = obv.iloc[i-1] - volume.iloc[i]
            else:
                obv.iloc[i] = obv.iloc[i-1]
        
        return obv
    
    def _calculate_vwap(self, data: pd.DataFrame) -> pd.Series:
        """Calculate Volume Weighted Average Price"""
        typical_price = (data['High'] + data['Low'] + data['Close']) / 3
        vwap = (typical_price * data['Volume']).cumsum() / data['Volume'].cumsum()
        return vwap
    
    def _calculate_adl(self, data: pd.DataFrame) -> pd.Series:
        """Calculate Accumulation/Distribution Line"""
        money_flow_multiplier = ((data['Close'] - data['Low']) - (data['High'] - data['Close'])) / (data['High'] - data['Low'])
        money_flow_volume = money_flow_multiplier * data['Volume']
        adl = money_flow_volume.cumsum()
        return adl
    
    def _calculate_mfi(self, data: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate Money Flow Index"""
        typical_price = (data['High'] + data['Low'] + data['Close']) / 3
        money_flow = typical_price * data['Volume']
        
        positive_flow = pd.Series(0.0, index=data.index, dtype=float)
        negative_flow = pd.Series(0.0, index=data.index, dtype=float)
        
        for i in range(1, len(typical_price)):
            if typical_price.iloc[i] > typical_price.iloc[i-1]:
                positive_flow.iloc[i] = money_flow.iloc[i]
            elif typical_price.iloc[i] < typical_price.iloc[i-1]:
                negative_flow.iloc[i] = money_flow.iloc[i]
        
        positive_mf = positive_flow.rolling(window=period).sum()
        negative_mf = negative_flow.rolling(window=period).sum()
        
        mfi = 100 - (100 / (1 + positive_mf / negative_mf))
        return mfi
    
    def _calculate_volume_roc(self, volume: pd.Series, period: int = 10) -> pd.Series:
        """Calculate Volume Rate of Change"""
        return ((volume - volume.shift(period)) / volume.shift(period)) * 100
    
    def _calculate_cmf(self, data: pd.DataFrame, period: int = 20) -> pd.Series:
        """Calculate Chaikin Money Flow"""
        money_flow_multiplier = ((data['Close'] - data['Low']) - (data['High'] - data['Close'])) / (data['High'] - data['Low'])
        money_flow_volume = money_flow_multiplier * data['Volume']
        cmf = money_flow_volume.rolling(window=period).sum() / data['Volume'].rolling(window=period).sum()
        return cmf
    
    def _calculate_vpt(self, data: pd.DataFrame) -> pd.Series:
        """Calculate Volume Price Trend"""
        price_change = data['Close'].pct_change()
        vpt = (price_change * data['Volume']).cumsum()
        return vpt
    
    def _calculate_pvt(self, data: pd.DataFrame) -> pd.Series:
        """Calculate Price Volume Trend"""
        pvt = pd.Series(index=data.index, dtype=float)
        pvt.iloc[0] = 0
        
        for i in range(1, len(data)):
            if data['Close'].iloc[i] > data['Close'].iloc[i-1]:
                pvt.iloc[i] = pvt.iloc[i-1] + data['Volume'].iloc[i]
            elif data['Close'].iloc[i] < data['Close'].iloc[i-1]:
                pvt.iloc[i] = pvt.iloc[i-1] - data['Volume'].iloc[i]
            else:
                pvt.iloc[i] = pvt.iloc[i-1]
        
        return pvt
    
    def _calculate_vw_rsi(self, data: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate Volume Weighted RSI"""
        price_change = data['Close'].diff()
        volume_weighted_change = price_change * data['Volume']
        
        gain = volume_weighted_change.where(volume_weighted_change > 0, 0).rolling(window=period).sum()
        loss = (-volume_weighted_change.where(volume_weighted_change < 0, 0)).rolling(window=period).sum()
        
        rs = gain / loss
        vw_rsi = 100 - (100 / (1 + rs))
        return vw_rsi
    
    def _calculate_vw_macd(self, data: pd.DataFrame) -> pd.Series:
        """Calculate Volume Weighted MACD"""
        volume_weighted_price = (data['Close'] * data['Volume']).rolling(window=12).sum() / data['Volume'].rolling(window=12).sum()
        volume_weighted_price_26 = (data['Close'] * data['Volume']).rolling(window=26).sum() / data['Volume'].rolling(window=26).sum()
        
        vw_macd = volume_weighted_price - volume_weighted_price_26
        return vw_macd
    
    def _calculate_volume_breakout(self, data: pd.DataFrame, period: int = 20) -> pd.Series:
        """Calculate Volume Breakout Indicator"""
        volume_high = data['Volume'].rolling(window=period).max()
        volume_breakout = (data['Volume'] > volume_high.shift(1)).astype(int)
        return volume_breakout
    
    def _calculate_volume_momentum(self, data: pd.DataFrame, period: int = 10) -> pd.Series:
        """Calculate Volume Momentum"""
        volume_sma = data['Volume'].rolling(window=period).mean()
        volume_momentum = (data['Volume'] - volume_sma) / volume_sma
        return volume_momentum
    
    def _calculate_volume_force(self, data: pd.DataFrame, period: int = 13) -> pd.Series:
        """Calculate Volume Force Index"""
        price_change = data['Close'].diff()
        volume_force = price_change * data['Volume']
        volume_force_sma = volume_force.rolling(window=period).mean()
        return volume_force_sma
    
    def _calculate_volume_oscillator(self, data: pd.DataFrame, short_period: int = 10, long_period: int = 20) -> pd.Series:
        """Calculate Volume Oscillator"""
        short_volume_sma = data['Volume'].rolling(window=short_period).mean()
        long_volume_sma = data['Volume'].rolling(window=long_period).mean()
        volume_oscillator = ((short_volume_sma - long_volume_sma) / long_volume_sma) * 100
        return volume_oscillator
    
    def _calculate_volume_trend_strength(self, data: pd.DataFrame, period: int = 20) -> pd.Series:
        """Calculate Volume Trend Strength"""
        volume_sma = data['Volume'].rolling(window=period).mean()
        volume_std = data['Volume'].rolling(window=period).std()
        volume_trend_strength = (data['Volume'] - volume_sma) / volume_std
        return volume_trend_strength
    
    def get_volume_signals(self, data: pd.DataFrame) -> Dict:
        """
        Generate volume-based trading signals
        
        Args:
            data: DataFrame with volume indicators
            
        Returns:
            Dictionary with volume signals
        """
        try:
            if data.empty:
                return {}
            
            latest = data.iloc[-1]
            prev = data.iloc[-2] if len(data) > 1 else latest
            
            signals = {
                'volume_trend': 'neutral',
                'volume_momentum': 'neutral',
                'volume_breakout': False,
                'obv_trend': 'neutral',
                'mfi_signal': 'neutral',
                'vwap_signal': 'neutral',
                'volume_score': 0.0
            }
            
            # Volume trend analysis
            if latest['Volume_Ratio'] > 1.5:
                signals['volume_trend'] = 'high'
            elif latest['Volume_Ratio'] > 1.2:
                signals['volume_trend'] = 'above_average'
            elif latest['Volume_Ratio'] < 0.8:
                signals['volume_trend'] = 'low'
            
            # Volume momentum
            if latest['Volume_Momentum'] > 0.2:
                signals['volume_momentum'] = 'bullish'
            elif latest['Volume_Momentum'] < -0.2:
                signals['volume_momentum'] = 'bearish'
            
            # Volume breakout
            signals['volume_breakout'] = bool(latest['Volume_Breakout'])
            
            # OBV trend
            if 'OBV' in data.columns and len(data) > 20:
                obv_trend = data['OBV'].iloc[-5:].mean() - data['OBV'].iloc[-20:-5].mean()
                if obv_trend > 0:
                    signals['obv_trend'] = 'bullish'
                elif obv_trend < 0:
                    signals['obv_trend'] = 'bearish'
            
            # MFI signal
            if 'MFI' in data.columns:
                if latest['MFI'] > 80:
                    signals['mfi_signal'] = 'overbought'
                elif latest['MFI'] < 20:
                    signals['mfi_signal'] = 'oversold'
                elif latest['MFI'] > 50:
                    signals['mfi_signal'] = 'bullish'
                else:
                    signals['mfi_signal'] = 'bearish'
            
            # VWAP signal
            if 'VWAP' in data.columns:
                if latest['Close'] > latest['VWAP']:
                    signals['vwap_signal'] = 'bullish'
                else:
                    signals['vwap_signal'] = 'bearish'
            
            # Calculate overall volume score
            volume_score = 0.0
            
            # Volume trend contribution (30%)
            if signals['volume_trend'] == 'high':
                volume_score += 0.3
            elif signals['volume_trend'] == 'above_average':
                volume_score += 0.2
            elif signals['volume_trend'] == 'low':
                volume_score -= 0.1
            
            # Volume momentum contribution (25%)
            if signals['volume_momentum'] == 'bullish':
                volume_score += 0.25
            elif signals['volume_momentum'] == 'bearish':
                volume_score -= 0.25
            
            # Volume breakout contribution (20%)
            if signals['volume_breakout']:
                volume_score += 0.2
            
            # OBV trend contribution (15%)
            if signals['obv_trend'] == 'bullish':
                volume_score += 0.15
            elif signals['obv_trend'] == 'bearish':
                volume_score -= 0.15
            
            # MFI signal contribution (10%)
            if signals['mfi_signal'] == 'bullish':
                volume_score += 0.1
            elif signals['mfi_signal'] == 'bearish':
                volume_score -= 0.1
            
            signals['volume_score'] = min(max(volume_score, 0.0), 1.0)
            
            return signals
            
        except Exception as e:
            logger.error(f"Error generating volume signals: {str(e)}")
            return {}
    
    def get_volume_summary(self, data: pd.DataFrame) -> str:
        """
        Generate a summary of volume analysis
        
        Args:
            data: DataFrame with volume indicators
            
        Returns:
            String summary of volume analysis
        """
        try:
            if data.empty:
                return "No volume data available for analysis."
            
            signals = self.get_volume_signals(data)
            latest = data.iloc[-1]
            
            summary_parts = []
            
            # Volume trend summary
            if signals['volume_trend'] == 'high':
                summary_parts.append("📈 HIGH VOLUME: Trading volume is significantly above average, indicating strong market interest")
            elif signals['volume_trend'] == 'above_average':
                summary_parts.append("📊 ABOVE AVERAGE VOLUME: Volume is above normal levels, suggesting increased activity")
            elif signals['volume_trend'] == 'low':
                summary_parts.append("📉 LOW VOLUME: Trading volume is below average, indicating weak market participation")
            
            # Volume momentum
            if signals['volume_momentum'] == 'bullish':
                summary_parts.append("🚀 BULLISH MOMENTUM: Volume is increasing with price, suggesting strong buying pressure")
            elif signals['volume_momentum'] == 'bearish':
                summary_parts.append("📉 BEARISH MOMENTUM: Volume is increasing with declining prices, suggesting selling pressure")
            
            # Volume breakout
            if signals['volume_breakout']:
                summary_parts.append("💥 VOLUME BREAKOUT: Volume has broken above recent highs, indicating potential trend change")
            
            # OBV trend
            if signals['obv_trend'] == 'bullish':
                summary_parts.append("💰 ACCUMULATION: On-Balance Volume shows money flowing into the stock")
            elif signals['obv_trend'] == 'bearish':
                summary_parts.append("💸 DISTRIBUTION: On-Balance Volume shows money flowing out of the stock")
            
            # MFI signal
            if signals['mfi_signal'] == 'overbought':
                summary_parts.append("⚠️ OVERBOUGHT: Money Flow Index indicates potential reversal from overbought conditions")
            elif signals['mfi_signal'] == 'oversold':
                summary_parts.append("🔄 OVERSOLD: Money Flow Index indicates potential reversal from oversold conditions")
            
            # VWAP signal
            if signals['vwap_signal'] == 'bullish':
                summary_parts.append("📊 ABOVE VWAP: Price is above Volume Weighted Average Price, indicating bullish momentum")
            else:
                summary_parts.append("📊 BELOW VWAP: Price is below Volume Weighted Average Price, indicating bearish pressure")
            
            # Overall volume score
            volume_score = signals['volume_score']
            if volume_score > 0.7:
                summary_parts.append(f"🎯 STRONG VOLUME SIGNALS: Overall volume analysis score is {volume_score:.1%}, indicating very favorable volume conditions")
            elif volume_score > 0.5:
                summary_parts.append(f"✅ GOOD VOLUME SIGNALS: Overall volume analysis score is {volume_score:.1%}, indicating favorable volume conditions")
            elif volume_score > 0.3:
                summary_parts.append(f"⚠️ MIXED VOLUME SIGNALS: Overall volume analysis score is {volume_score:.1%}, indicating mixed volume conditions")
            else:
                summary_parts.append(f"❌ WEAK VOLUME SIGNALS: Overall volume analysis score is {volume_score:.1%}, indicating unfavorable volume conditions")
            
            return " | ".join(summary_parts)
            
        except Exception as e:
            logger.error(f"Error generating volume summary: {str(e)}")
            return "Error generating volume analysis summary." 
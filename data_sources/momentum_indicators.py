"""
Advanced Momentum Indicators Module
Sophisticated momentum-based technical indicators for stock prediction
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class MomentumIndicators:
    """Advanced momentum indicators for stock prediction"""
    
    def __init__(self):
        self.momentum_indicators = {}
    
    def calculate_all_momentum_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate all momentum-based indicators
        
        Args:
            data: OHLCV DataFrame
            
        Returns:
            DataFrame with momentum indicators added
        """
        try:
            if data.empty:
                logger.warning("No data available for momentum analysis")
                return data
            
            # Price momentum indicators
            data = self._add_price_momentum_indicators(data)
            
            # Rate of change indicators
            data = self._add_rate_of_change_indicators(data)
            
            # Stochastic indicators
            data = self._add_stochastic_indicators(data)
            
            # Williams indicators
            data = self._add_williams_indicators(data)
            
            # Commodity Channel Index
            data = self._add_cci_indicators(data)
            
            # Momentum oscillators
            data = self._add_momentum_oscillators(data)
            
            # Advanced momentum patterns
            data = self._add_momentum_patterns(data)
            
            return data
            
        except Exception as e:
            logger.error(f"Error calculating momentum indicators: {str(e)}")
            return data
    
    def _add_price_momentum_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add price-based momentum indicators"""
        try:
            # Price Rate of Change (ROC)
            data['ROC_10'] = self._calculate_roc(data['Close'], 10)
            data['ROC_20'] = self._calculate_roc(data['Close'], 20)
            data['ROC_30'] = self._calculate_roc(data['Close'], 30)
            
            # Momentum
            data['Momentum_10'] = self._calculate_momentum(data['Close'], 10)
            data['Momentum_20'] = self._calculate_momentum(data['Close'], 20)
            
            # Price Oscillator
            data['Price_Oscillator'] = self._calculate_price_oscillator(data['Close'])
            
            # Detrended Price Oscillator
            data['DPO'] = self._calculate_dpo(data['Close'])
            
            # Price Channel
            data['Price_Channel_High'] = data['High'].rolling(window=20).max()
            data['Price_Channel_Low'] = data['Low'].rolling(window=20).min()
            data['Price_Channel_Mid'] = (data['Price_Channel_High'] + data['Price_Channel_Low']) / 2
            
            return data
            
        except Exception as e:
            logger.error(f"Error adding price momentum indicators: {str(e)}")
            return data
    
    def _add_rate_of_change_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add rate of change indicators"""
        try:
            # Rate of Change Percentage
            data['ROCP_10'] = self._calculate_rocp(data['Close'], 10)
            data['ROCP_20'] = self._calculate_rocp(data['Close'], 20)
            
            # Rate of Change Ratio
            data['ROCR_10'] = self._calculate_rocr(data['Close'], 10)
            data['ROCR_20'] = self._calculate_rocr(data['Close'], 20)
            
            # Triple Exponential Average (TRIX)
            data['TRIX'] = self._calculate_trix(data['Close'])
            data['TRIX_Signal'] = data['TRIX'].ewm(span=9).mean()
            data['TRIX_Histogram'] = data['TRIX'] - data['TRIX_Signal']
            
            # Ultimate Oscillator
            data['Ultimate_Oscillator'] = self._calculate_ultimate_oscillator(data)
            
            return data
            
        except Exception as e:
            logger.error(f"Error adding rate of change indicators: {str(e)}")
            return data
    
    def _add_stochastic_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add stochastic indicators"""
        try:
            # Stochastic Oscillator
            data['Stoch_K'] = self._calculate_stochastic_k(data)
            data['Stoch_D'] = data['Stoch_K'].rolling(window=3).mean()
            data['Stoch_Slow_K'] = data['Stoch_K'].rolling(window=3).mean()
            data['Stoch_Slow_D'] = data['Stoch_Slow_K'].rolling(window=3).mean()
            
            # Stochastic RSI
            data['Stoch_RSI'] = self._calculate_stochastic_rsi(data)
            
            # Williams %R
            data['Williams_R'] = self._calculate_williams_r(data)
            
            return data
            
        except Exception as e:
            logger.error(f"Error adding stochastic indicators: {str(e)}")
            return data
    
    def _add_williams_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add Williams indicators"""
        try:
            # Williams %R (already calculated above)
            # Williams Alligator
            data['Alligator_Jaw'] = self._calculate_alligator_jaw(data)
            data['Alligator_Teeth'] = self._calculate_alligator_teeth(data)
            data['Alligator_Lips'] = self._calculate_alligator_lips(data)
            
            # Williams Fractals
            data['Fractal_High'] = self._calculate_fractal_high(data)
            data['Fractal_Low'] = self._calculate_fractal_low(data)
            
            return data
            
        except Exception as e:
            logger.error(f"Error adding Williams indicators: {str(e)}")
            return data
    
    def _add_cci_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add Commodity Channel Index indicators"""
        try:
            # Commodity Channel Index
            data['CCI'] = self._calculate_cci(data)
            
            # CCI Divergence
            data['CCI_Divergence'] = self._calculate_cci_divergence(data)
            
            return data
            
        except Exception as e:
            logger.error(f"Error adding CCI indicators: {str(e)}")
            return data
    
    def _add_momentum_oscillators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add momentum oscillators"""
        try:
            # Relative Vigor Index
            data['RVI'] = self._calculate_rvi(data)
            data['RVI_Signal'] = data['RVI'].rolling(window=4).mean()
            
            # Chande Momentum Oscillator
            data['CMO'] = self._calculate_cmo(data['Close'])
            
            # Awesome Oscillator
            data['AO'] = self._calculate_awesome_oscillator(data)
            
            # Accelerator Oscillator
            data['AC'] = self._calculate_accelerator_oscillator(data)
            
            # Ichimoku Cloud
            data = self._add_ichimoku_indicators(data)
            
            return data
            
        except Exception as e:
            logger.error(f"Error adding momentum oscillators: {str(e)}")
            return data
    
    def _add_momentum_patterns(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add momentum pattern recognition"""
        try:
            # Momentum Divergence
            data['Price_Momentum_Divergence'] = self._calculate_momentum_divergence(data)
            
            # Momentum Breakout
            data['Momentum_Breakout'] = self._calculate_momentum_breakout(data)
            
            # Momentum Convergence
            data['Momentum_Convergence'] = self._calculate_momentum_convergence(data)
            
            # Momentum Strength
            data['Momentum_Strength'] = self._calculate_momentum_strength(data)
            
            return data
            
        except Exception as e:
            logger.error(f"Error adding momentum patterns: {str(e)}")
            return data
    
    def _add_ichimoku_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add Ichimoku Cloud indicators"""
        try:
            # Tenkan-sen (Conversion Line)
            data['Tenkan_sen'] = (data['High'].rolling(window=9).max() + data['Low'].rolling(window=9).min()) / 2
            
            # Kijun-sen (Base Line)
            data['Kijun_sen'] = (data['High'].rolling(window=26).max() + data['Low'].rolling(window=26).min()) / 2
            
            # Senkou Span A (Leading Span A)
            data['Senkou_Span_A'] = ((data['Tenkan_sen'] + data['Kijun_sen']) / 2).shift(26)
            
            # Senkou Span B (Leading Span B)
            data['Senkou_Span_B'] = ((data['High'].rolling(window=52).max() + data['Low'].rolling(window=52).min()) / 2).shift(26)
            
            # Chikou Span (Lagging Span)
            data['Chikou_Span'] = data['Close'].shift(-26)
            
            return data
            
        except Exception as e:
            logger.error(f"Error adding Ichimoku indicators: {str(e)}")
            return data
    
    # Calculation methods
    def _calculate_roc(self, series: pd.Series, period: int) -> pd.Series:
        """Calculate Rate of Change"""
        return ((series - series.shift(period)) / series.shift(period)) * 100
    
    def _calculate_momentum(self, series: pd.Series, period: int) -> pd.Series:
        """Calculate Momentum"""
        return series - series.shift(period)
    
    def _calculate_price_oscillator(self, series: pd.Series) -> pd.Series:
        """Calculate Price Oscillator"""
        sma_10 = series.rolling(window=10).mean()
        sma_20 = series.rolling(window=20).mean()
        return ((sma_10 - sma_20) / sma_20) * 100
    
    def _calculate_dpo(self, series: pd.Series, period: int = 20) -> pd.Series:
        """Calculate Detrended Price Oscillator"""
        sma = series.rolling(window=period).mean()
        return series - sma.shift(period // 2 + 1)
    
    def _calculate_rocp(self, series: pd.Series, period: int) -> pd.Series:
        """Calculate Rate of Change Percentage"""
        return ((series - series.shift(period)) / series.shift(period)) * 100
    
    def _calculate_rocr(self, series: pd.Series, period: int) -> pd.Series:
        """Calculate Rate of Change Ratio"""
        return series / series.shift(period)
    
    def _calculate_trix(self, series: pd.Series, period: int = 15) -> pd.Series:
        """Calculate TRIX"""
        ema1 = series.ewm(span=period).mean()
        ema2 = ema1.ewm(span=period).mean()
        ema3 = ema2.ewm(span=period).mean()
        trix = ((ema3 - ema3.shift(1)) / ema3.shift(1)) * 100
        return trix
    
    def _calculate_ultimate_oscillator(self, data: pd.DataFrame, period1: int = 7, period2: int = 14, period3: int = 28) -> pd.Series:
        """Calculate Ultimate Oscillator"""
        tr = pd.DataFrame()
        tr['h-l'] = data['High'] - data['Low']
        tr['h-pc'] = abs(data['High'] - data['Close'].shift(1))
        tr['l-pc'] = abs(data['Low'] - data['Close'].shift(1))
        tr['tr'] = tr[['h-l', 'h-pc', 'l-pc']].max(axis=1)
        
        bp = pd.DataFrame()
        bp['close-low'] = data['Close'] - data['Low']
        bp['high-close'] = data['High'] - data['Close']
        bp['bp'] = np.where(bp['close-low'] <= bp['high-close'], bp['close-low'], 0)
        
        avg7 = bp['bp'].rolling(window=period1).sum() / tr['tr'].rolling(window=period1).sum()
        avg14 = bp['bp'].rolling(window=period2).sum() / tr['tr'].rolling(window=period2).sum()
        avg28 = bp['bp'].rolling(window=period3).sum() / tr['tr'].rolling(window=period3).sum()
        
        uo = 100 * ((4 * avg7) + (2 * avg14) + avg28) / (4 + 2 + 1)
        return uo
    
    def _calculate_stochastic_k(self, data: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate Stochastic %K"""
        lowest_low = data['Low'].rolling(window=period).min()
        highest_high = data['High'].rolling(window=period).max()
        k = ((data['Close'] - lowest_low) / (highest_high - lowest_low)) * 100
        return k
    
    def _calculate_stochastic_rsi(self, data: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate Stochastic RSI"""
        # Calculate RSI first
        delta = data['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        
        # Calculate Stochastic RSI
        rsi_min = rsi.rolling(window=period).min()
        rsi_max = rsi.rolling(window=period).max()
        stoch_rsi = ((rsi - rsi_min) / (rsi_max - rsi_min)) * 100
        return stoch_rsi
    
    def _calculate_williams_r(self, data: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate Williams %R"""
        highest_high = data['High'].rolling(window=period).max()
        lowest_low = data['Low'].rolling(window=period).min()
        williams_r = ((highest_high - data['Close']) / (highest_high - lowest_low)) * -100
        return williams_r
    
    def _calculate_alligator_jaw(self, data: pd.DataFrame, period: int = 13) -> pd.Series:
        """Calculate Alligator Jaw"""
        return (data['High'].rolling(window=period).max() + data['Low'].rolling(window=period).min()) / 2
    
    def _calculate_alligator_teeth(self, data: pd.DataFrame, period: int = 8) -> pd.Series:
        """Calculate Alligator Teeth"""
        return (data['High'].rolling(window=period).max() + data['Low'].rolling(window=period).min()) / 2
    
    def _calculate_alligator_lips(self, data: pd.DataFrame, period: int = 5) -> pd.Series:
        """Calculate Alligator Lips"""
        return (data['High'].rolling(window=period).max() + data['Low'].rolling(window=period).min()) / 2
    
    def _calculate_fractal_high(self, data: pd.DataFrame, period: int = 5) -> pd.Series:
        """Calculate Fractal High"""
        return data['High'].rolling(window=period, center=True).max()
    
    def _calculate_fractal_low(self, data: pd.DataFrame, period: int = 5) -> pd.Series:
        """Calculate Fractal Low"""
        return data['Low'].rolling(window=period, center=True).min()
    
    def _calculate_cci(self, data: pd.DataFrame, period: int = 20) -> pd.Series:
        """Calculate Commodity Channel Index"""
        typical_price = (data['High'] + data['Low'] + data['Close']) / 3
        sma = typical_price.rolling(window=period).mean()
        mad = typical_price.rolling(window=period).apply(lambda x: np.mean(np.abs(x - x.mean())))
        cci = (typical_price - sma) / (0.015 * mad)
        return cci
    
    def _calculate_cci_divergence(self, data: pd.DataFrame) -> pd.Series:
        """Calculate CCI Divergence"""
        cci = self._calculate_cci(data)
        price_high = data['High'].rolling(window=10).max()
        cci_high = cci.rolling(window=10).max()
        
        divergence = np.where(
            (data['Close'] > price_high.shift(1)) & (cci < cci_high.shift(1)),
            -1,  # Bearish divergence
            np.where(
                (data['Close'] < data['Low'].rolling(window=10).min().shift(1)) & (cci > cci.rolling(window=10).min().shift(1)),
                1,  # Bullish divergence
                0   # No divergence
            )
        )
        return pd.Series(divergence, index=data.index)
    
    def _calculate_rvi(self, data: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate Relative Vigor Index"""
        numerator = (data['Close'] - data['Open'] + 2 * (data['Close'].shift(1) - data['Open'].shift(1)) + 
                    2 * (data['Close'].shift(2) - data['Open'].shift(2)) + (data['Close'].shift(3) - data['Open'].shift(3))) / 6
        denominator = (data['High'] - data['Low'] + 2 * (data['High'].shift(1) - data['Low'].shift(1)) + 
                      2 * (data['High'].shift(2) - data['Low'].shift(2)) + (data['High'].shift(3) - data['Low'].shift(3))) / 6
        
        rvi = numerator.rolling(window=period).sum() / denominator.rolling(window=period).sum()
        return rvi
    
    def _calculate_cmo(self, series: pd.Series, period: int = 14) -> pd.Series:
        """Calculate Chande Momentum Oscillator"""
        change = series.diff()
        gains = change.where(change > 0, 0).rolling(window=period).sum()
        losses = (-change.where(change < 0, 0)).rolling(window=period).sum()
        cmo = ((gains - losses) / (gains + losses)) * 100
        return cmo
    
    def _calculate_awesome_oscillator(self, data: pd.DataFrame) -> pd.Series:
        """Calculate Awesome Oscillator"""
        median_price = (data['High'] + data['Low']) / 2
        ao = median_price.rolling(window=5).mean() - median_price.rolling(window=34).mean()
        return ao
    
    def _calculate_accelerator_oscillator(self, data: pd.DataFrame) -> pd.Series:
        """Calculate Accelerator Oscillator"""
        ao = self._calculate_awesome_oscillator(data)
        ac = ao - ao.rolling(window=5).mean()
        return ac
    
    def _calculate_momentum_divergence(self, data: pd.DataFrame) -> pd.Series:
        """Calculate Momentum Divergence"""
        roc = self._calculate_roc(data['Close'], 10)
        price_high = data['Close'].rolling(window=10).max()
        roc_high = roc.rolling(window=10).max()
        
        divergence = np.where(
            (data['Close'] > price_high.shift(1)) & (roc < roc_high.shift(1)),
            -1,  # Bearish divergence
            np.where(
                (data['Close'] < data['Close'].rolling(window=10).min().shift(1)) & (roc > roc.rolling(window=10).min().shift(1)),
                1,  # Bullish divergence
                0   # No divergence
            )
        )
        return pd.Series(divergence, index=data.index)
    
    def _calculate_momentum_breakout(self, data: pd.DataFrame) -> pd.Series:
        """Calculate Momentum Breakout"""
        roc = self._calculate_roc(data['Close'], 10)
        roc_std = roc.rolling(window=20).std()
        breakout = np.where(roc > roc.rolling(window=20).mean() + 2 * roc_std, 1, 0)
        return pd.Series(breakout, index=data.index)
    
    def _calculate_momentum_convergence(self, data: pd.DataFrame) -> pd.Series:
        """Calculate Momentum Convergence"""
        roc_10 = self._calculate_roc(data['Close'], 10)
        roc_20 = self._calculate_roc(data['Close'], 20)
        convergence = np.where(
            (roc_10 > 0) & (roc_20 > 0) & (roc_10 > roc_20),
            1,  # Bullish convergence
            np.where(
                (roc_10 < 0) & (roc_20 < 0) & (roc_10 < roc_20),
                -1,  # Bearish convergence
                0   # No convergence
            )
        )
        return pd.Series(convergence, index=data.index)
    
    def _calculate_momentum_strength(self, data: pd.DataFrame) -> pd.Series:
        """Calculate Momentum Strength"""
        roc = self._calculate_roc(data['Close'], 10)
        roc_abs = abs(roc)
        strength = roc_abs.rolling(window=20).mean()
        return strength
    
    def get_momentum_signals(self, data: pd.DataFrame) -> Dict:
        """
        Generate momentum-based trading signals
        
        Args:
            data: DataFrame with momentum indicators
            
        Returns:
            Dictionary with momentum signals
        """
        try:
            if data.empty:
                return {}
            
            latest = data.iloc[-1]
            
            signals = {
                'momentum_trend': 'neutral',
                'momentum_strength': 'weak',
                'momentum_divergence': 'none',
                'momentum_breakout': False,
                'stochastic_signal': 'neutral',
                'williams_signal': 'neutral',
                'cci_signal': 'neutral',
                'trix_signal': 'neutral',
                'momentum_score': 0.0
            }
            
            # Momentum trend analysis
            if 'ROC_10' in data.columns and 'ROC_20' in data.columns:
                roc_10 = latest['ROC_10']
                roc_20 = latest['ROC_20']
                
                if roc_10 > 0 and roc_20 > 0 and roc_10 > roc_20:
                    signals['momentum_trend'] = 'strong_bullish'
                elif roc_10 > 0 and roc_20 > 0:
                    signals['momentum_trend'] = 'bullish'
                elif roc_10 < 0 and roc_20 < 0 and roc_10 < roc_20:
                    signals['momentum_trend'] = 'strong_bearish'
                elif roc_10 < 0 and roc_20 < 0:
                    signals['momentum_trend'] = 'bearish'
            
            # Momentum strength
            if 'Momentum_Strength' in data.columns:
                strength = latest['Momentum_Strength']
                if strength > 5:
                    signals['momentum_strength'] = 'strong'
                elif strength > 2:
                    signals['momentum_strength'] = 'moderate'
                else:
                    signals['momentum_strength'] = 'weak'
            
            # Momentum divergence
            if 'Price_Momentum_Divergence' in data.columns:
                divergence = latest['Price_Momentum_Divergence']
                if divergence == 1:
                    signals['momentum_divergence'] = 'bullish'
                elif divergence == -1:
                    signals['momentum_divergence'] = 'bearish'
            
            # Momentum breakout
            if 'Momentum_Breakout' in data.columns:
                signals['momentum_breakout'] = bool(latest['Momentum_Breakout'])
            
            # Stochastic signals
            if 'Stoch_K' in data.columns and 'Stoch_D' in data.columns:
                stoch_k = latest['Stoch_K']
                stoch_d = latest['Stoch_D']
                
                if stoch_k > 80 and stoch_d > 80:
                    signals['stochastic_signal'] = 'overbought'
                elif stoch_k < 20 and stoch_d < 20:
                    signals['stochastic_signal'] = 'oversold'
                elif stoch_k > stoch_d:
                    signals['stochastic_signal'] = 'bullish'
                else:
                    signals['stochastic_signal'] = 'bearish'
            
            # Williams %R signals
            if 'Williams_R' in data.columns:
                williams_r = latest['Williams_R']
                if williams_r < -80:
                    signals['williams_signal'] = 'oversold'
                elif williams_r > -20:
                    signals['williams_signal'] = 'overbought'
                elif williams_r > -50:
                    signals['williams_signal'] = 'bullish'
                else:
                    signals['williams_signal'] = 'bearish'
            
            # CCI signals
            if 'CCI' in data.columns:
                cci = latest['CCI']
                if cci > 100:
                    signals['cci_signal'] = 'overbought'
                elif cci < -100:
                    signals['cci_signal'] = 'oversold'
                elif cci > 0:
                    signals['cci_signal'] = 'bullish'
                else:
                    signals['cci_signal'] = 'bearish'
            
            # TRIX signals
            if 'TRIX' in data.columns and 'TRIX_Signal' in data.columns:
                trix = latest['TRIX']
                trix_signal = latest['TRIX_Signal']
                
                if trix > trix_signal and trix > 0:
                    signals['trix_signal'] = 'bullish'
                elif trix < trix_signal and trix < 0:
                    signals['trix_signal'] = 'bearish'
                elif trix > trix_signal:
                    signals['trix_signal'] = 'crossover_bullish'
                else:
                    signals['trix_signal'] = 'crossover_bearish'
            
            # Calculate overall momentum score
            momentum_score = 0.0
            
            # Momentum trend contribution (30%)
            if signals['momentum_trend'] == 'strong_bullish':
                momentum_score += 0.3
            elif signals['momentum_trend'] == 'bullish':
                momentum_score += 0.2
            elif signals['momentum_trend'] == 'strong_bearish':
                momentum_score -= 0.3
            elif signals['momentum_trend'] == 'bearish':
                momentum_score -= 0.2
            
            # Momentum strength contribution (20%)
            if signals['momentum_strength'] == 'strong':
                momentum_score += 0.2
            elif signals['momentum_strength'] == 'moderate':
                momentum_score += 0.1
            elif signals['momentum_strength'] == 'weak':
                momentum_score -= 0.1
            
            # Momentum divergence contribution (15%)
            if signals['momentum_divergence'] == 'bullish':
                momentum_score += 0.15
            elif signals['momentum_divergence'] == 'bearish':
                momentum_score -= 0.15
            
            # Momentum breakout contribution (10%)
            if signals['momentum_breakout']:
                momentum_score += 0.1
            
            # Stochastic signal contribution (10%)
            if signals['stochastic_signal'] == 'bullish':
                momentum_score += 0.1
            elif signals['stochastic_signal'] == 'bearish':
                momentum_score -= 0.1
            
            # Williams signal contribution (5%)
            if signals['williams_signal'] == 'bullish':
                momentum_score += 0.05
            elif signals['williams_signal'] == 'bearish':
                momentum_score -= 0.05
            
            # CCI signal contribution (5%)
            if signals['cci_signal'] == 'bullish':
                momentum_score += 0.05
            elif signals['cci_signal'] == 'bearish':
                momentum_score -= 0.05
            
            # TRIX signal contribution (5%)
            if signals['trix_signal'] == 'bullish':
                momentum_score += 0.05
            elif signals['trix_signal'] == 'bearish':
                momentum_score -= 0.05
            
            signals['momentum_score'] = min(max(momentum_score, 0.0), 1.0)
            
            return signals
            
        except Exception as e:
            logger.error(f"Error generating momentum signals: {str(e)}")
            return {}
    
    def get_momentum_summary(self, data: pd.DataFrame) -> str:
        """
        Generate a summary of momentum analysis
        
        Args:
            data: DataFrame with momentum indicators
            
        Returns:
            String summary of momentum analysis
        """
        try:
            if data.empty:
                return "No momentum data available for analysis."
            
            signals = self.get_momentum_signals(data)
            latest = data.iloc[-1]
            
            summary_parts = []
            
            # Momentum trend summary
            if signals['momentum_trend'] == 'strong_bullish':
                summary_parts.append("🚀 STRONG BULLISH MOMENTUM: Price momentum is accelerating upward with strong trend confirmation")
            elif signals['momentum_trend'] == 'bullish':
                summary_parts.append("📈 BULLISH MOMENTUM: Price momentum is positive and trending upward")
            elif signals['momentum_trend'] == 'strong_bearish':
                summary_parts.append("📉 STRONG BEARISH MOMENTUM: Price momentum is accelerating downward with strong trend confirmation")
            elif signals['momentum_trend'] == 'bearish':
                summary_parts.append("📉 BEARISH MOMENTUM: Price momentum is negative and trending downward")
            
            # Momentum strength
            if signals['momentum_strength'] == 'strong':
                summary_parts.append("💪 STRONG MOMENTUM: Momentum indicators show significant strength in the current trend")
            elif signals['momentum_strength'] == 'moderate':
                summary_parts.append("⚡ MODERATE MOMENTUM: Momentum indicators show moderate strength in the current trend")
            elif signals['momentum_strength'] == 'weak':
                summary_parts.append("🔄 WEAK MOMENTUM: Momentum indicators show weak strength, suggesting potential trend change")
            
            # Momentum divergence
            if signals['momentum_divergence'] == 'bullish':
                summary_parts.append("🔄 BULLISH DIVERGENCE: Price making lower lows while momentum making higher lows - potential reversal")
            elif signals['momentum_divergence'] == 'bearish':
                summary_parts.append("🔄 BEARISH DIVERGENCE: Price making higher highs while momentum making lower highs - potential reversal")
            
            # Momentum breakout
            if signals['momentum_breakout']:
                summary_parts.append("💥 MOMENTUM BREAKOUT: Momentum has broken above normal ranges, indicating strong trend acceleration")
            
            # Stochastic signals
            if signals['stochastic_signal'] == 'overbought':
                summary_parts.append("⚠️ STOCHASTIC OVERBOUGHT: Stochastic oscillator indicates potential reversal from overbought conditions")
            elif signals['stochastic_signal'] == 'oversold':
                summary_parts.append("🔄 STOCHASTIC OVERSOLD: Stochastic oscillator indicates potential reversal from oversold conditions")
            elif signals['stochastic_signal'] == 'bullish':
                summary_parts.append("📈 STOCHASTIC BULLISH: Stochastic oscillator shows bullish momentum")
            
            # Williams %R signals
            if signals['williams_signal'] == 'oversold':
                summary_parts.append("🔄 WILLIAMS OVERSOLD: Williams %R indicates potential reversal from oversold conditions")
            elif signals['williams_signal'] == 'overbought':
                summary_parts.append("⚠️ WILLIAMS OVERBOUGHT: Williams %R indicates potential reversal from overbought conditions")
            
            # CCI signals
            if signals['cci_signal'] == 'overbought':
                summary_parts.append("⚠️ CCI OVERBOUGHT: Commodity Channel Index indicates potential reversal from overbought conditions")
            elif signals['cci_signal'] == 'oversold':
                summary_parts.append("🔄 CCI OVERSOLD: Commodity Channel Index indicates potential reversal from oversold conditions")
            
            # TRIX signals
            if signals['trix_signal'] == 'bullish':
                summary_parts.append("📈 TRIX BULLISH: TRIX indicator shows strong bullish momentum")
            elif signals['trix_signal'] == 'crossover_bullish':
                summary_parts.append("🔄 TRIX CROSSOVER: TRIX has crossed above signal line, indicating bullish momentum shift")
            
            # Overall momentum score
            momentum_score = signals['momentum_score']
            if momentum_score > 0.7:
                summary_parts.append(f"🎯 STRONG MOMENTUM SIGNALS: Overall momentum analysis score is {momentum_score:.1%}, indicating very favorable momentum conditions")
            elif momentum_score > 0.5:
                summary_parts.append(f"✅ GOOD MOMENTUM SIGNALS: Overall momentum analysis score is {momentum_score:.1%}, indicating favorable momentum conditions")
            elif momentum_score > 0.3:
                summary_parts.append(f"⚠️ MIXED MOMENTUM SIGNALS: Overall momentum analysis score is {momentum_score:.1%}, indicating mixed momentum conditions")
            else:
                summary_parts.append(f"❌ WEAK MOMENTUM SIGNALS: Overall momentum analysis score is {momentum_score:.1%}, indicating unfavorable momentum conditions")
            
            return " | ".join(summary_parts)
            
        except Exception as e:
            logger.error(f"Error generating momentum summary: {str(e)}")
            return "Error generating momentum analysis summary." 
#!/usr/bin/env python3
"""
CLI Stock Predictor - Top 5 Short-term Investment Picks
Command-line interface for finding the best short-term stock opportunities
"""

import argparse
import sys
import logging
from typing import List, Dict, Tuple
from datetime import datetime
import pandas as pd
from hybrid_predictor import HybridStockPredictor
from data_sources.market_symbols_api import MarketSymbolsAPI
from market_regime import get_market_summary, detect_market_regime

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class CLIPredictor:
    """Command-line interface for stock predictions"""
    
    def __init__(self):
        self.predictor = HybridStockPredictor()
        self.market_api = MarketSymbolsAPI()
        
        # Fallback stock lists for when dynamic discovery fails
        self.fallback_lists = {
            'tech': ['AAPL', 'GOOGL', 'MSFT', 'TSLA', 'AMZN', 'META', 'NVDA', 'NFLX', 'AMD', 'INTC'],
            'finance': ['JPM', 'BAC', 'WFC', 'GS', 'MS', 'C', 'USB', 'PNC', 'TFC', 'COF'],
            'healthcare': ['JNJ', 'PFE', 'UNH', 'ABBV', 'MRK', 'TMO', 'ABT', 'DHR', 'BMY', 'AMGN'],
            'energy': ['XOM', 'CVX', 'COP', 'EOG', 'SLB', 'PSX', 'VLO', 'MPC', 'OXY', 'HAL'],
            'consumer': ['KO', 'PEP', 'WMT', 'HD', 'MCD', 'SBUX', 'NKE', 'DIS', 'CMCSA', 'T'],
            'sp500': ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA', 'BRK-B', 'UNH', 'JNJ'],
            'growth': ['TSLA', 'NVDA', 'AMD', 'NFLX', 'META', 'AMZN', 'GOOGL', 'AAPL', 'MSFT', 'ADBE'],
            'value': ['BRK-B', 'JNJ', 'PG', 'KO', 'PEP', 'WMT', 'JPM', 'BAC', 'XOM', 'CVX'],
            'penny': ['SNDL', 'HEXO', 'ACB', 'TLRY', 'CGC', 'APHA', 'CRON', 'OGI', 'ACB', 'WEED']
        }
    
    def get_top_predictions(self, 
                          category: str = 'sp500', 
                          timeframe: str = '5d',
                          min_confidence: float = 60.0,
                          max_stocks: int = 20,
                          min_market_cap: float = 1e9) -> List[Dict]:
        """
        Get top predictions for short-term investments
        
        Args:
            category: Stock category to analyze
            timeframe: Prediction timeframe
            min_confidence: Minimum confidence threshold
            max_stocks: Maximum number of stocks to analyze
            min_market_cap: Minimum market cap in USD (default: $1B)
            
        Returns:
            List of top predictions sorted by potential
        """
        try:
            # Get stock list for category
            if ',' in category:
                # Use custom stock list
                stocks = category.split(',')[:max_stocks]
                print(f"📋 Using custom stock list: {len(stocks)} symbols")
            else:
                # Try dynamic stock discovery first
                print(f"🔍 Discovering stocks for category: {category}")
                stocks = self.market_api.get_stocks_by_category(
                    category=category,
                    max_stocks=max_stocks,
                    min_market_cap=min_market_cap
                )
                
                if not stocks:
                    # Fallback to predefined list
                    print(f"⚠️  Dynamic discovery failed, using fallback list for {category}")
                    if category in self.fallback_lists:
                        stocks = self.fallback_lists[category][:max_stocks]
                    else:
                        print(f"❌ Unknown category: {category}")
                        return []
            
            print(f"🔍 Analyzing {len(stocks)} stocks in {category} category...")
            print(f"⏰ Timeframe: {timeframe}")
            print(f"🎯 Minimum confidence: {min_confidence}%")
            print("-" * 80)
            
            # Get predictions for all stocks
            predictions = []
            
            for i, symbol in enumerate(stocks, 1):
                try:
                    print(f"📊 Analyzing {symbol} ({i}/{len(stocks)})...", end=" ")
                    
                    result = self.predictor.predict(symbol, timeframe=timeframe)
                    
                    if result.confidence >= min_confidence:
                        # Calculate potential score (prediction * confidence)
                        potential_score = abs(result.prediction) * (result.confidence / 100)
                        
                        # Get current price and technical data for sophisticated buy/sell calculations
                        try:
                            # Get more historical data for technical analysis
                            stock_data = self.predictor.yahoo_api.get_stock_data(symbol, period="30d")
                            current_price = stock_data['Close'].iloc[-1]
                            
                            # Calculate technical indicators
                            def calculate_sma(data, period):
                                return data['Close'].rolling(window=period).mean()
                            
                            def calculate_bollinger_bands(data, period=20, std_dev=2):
                                sma = data['Close'].rolling(window=period).mean()
                                std = data['Close'].rolling(window=period).std()
                                upper = sma + (std * std_dev)
                                lower = sma - (std * std_dev)
                                return upper, lower, sma
                            
                            def calculate_rsi(data, period=14):
                                delta = data['Close'].diff()
                                gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
                                loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
                                rs = gain / loss
                                rsi = 100 - (100 / (1 + rs))
                                return rsi
                            
                            # Calculate indicators
                            sma_20 = calculate_sma(stock_data, 20).iloc[-1]
                            sma_50 = calculate_sma(stock_data, 50).iloc[-1]
                            bb_upper, bb_lower, bb_middle = calculate_bollinger_bands(stock_data)
                            rsi = calculate_rsi(stock_data).iloc[-1]
                            
                            # Volume analysis
                            avg_volume = stock_data['Volume'].rolling(window=20).mean().iloc[-1]
                            current_volume = stock_data['Volume'].iloc[-1]
                            volume_ratio = current_volume / avg_volume if avg_volume > 0 else 1
                            
                            # Sentiment adjustment factor (0.8 to 1.2 range)
                            sentiment_factor = 1.0
                            if hasattr(result, 'sentiment_score') and result.sentiment_score:
                                # Normalize sentiment score to 0.8-1.2 range
                                sentiment_factor = 0.8 + (result.sentiment_score / 100) * 0.4
                            
                            # Technical analysis factors
                            technical_factor = 1.0
                            
                            # RSI-based adjustments
                            if rsi < 30:  # Oversold
                                technical_factor *= 1.1  # More bullish
                            elif rsi > 70:  # Overbought
                                technical_factor *= 0.9  # More bearish
                            
                            # Moving average alignment
                            if current_price > sma_20 > sma_50:  # Bullish alignment
                                technical_factor *= 1.05
                            elif current_price < sma_20 < sma_50:  # Bearish alignment
                                technical_factor *= 0.95
                            
                            # Bollinger Bands position
                            if current_price < bb_lower.iloc[-1]:  # Below lower band
                                technical_factor *= 1.1  # Potential bounce
                            elif current_price > bb_upper.iloc[-1]:  # Above upper band
                                technical_factor *= 0.9  # Potential reversal
                            
                            # Volume confirmation
                            volume_factor = 1.0
                            if volume_ratio > 1.5:  # High volume
                                volume_factor = 1.05
                            elif volume_ratio < 0.5:  # Low volume
                                volume_factor = 0.95
                            
                            # Enhanced buy/sell price calculation with multiple strategies
                            if result.prediction > 0:  # Bullish
                                # Calculate multiple price targets
                                base_target = current_price * (1 + result.prediction / 100)
                                adjusted_target = base_target * technical_factor * sentiment_factor * volume_factor
                                
                                # Strategy 1: Conservative buy/sell (lower risk)
                                conservative_buy = current_price * 0.95  # 5% below current
                                conservative_sell = current_price * (1 + (result.prediction * 0.7) / 100)  # 70% of prediction
                                
                                # Strategy 2: Aggressive buy/sell (higher potential)
                                aggressive_buy = current_price * 0.98  # 2% below current
                                aggressive_sell = current_price * (1 + (result.prediction * 1.2) / 100)  # 120% of prediction
                                
                                # Strategy 3: Technical-based buy/sell
                                if current_price > sma_20:
                                    tech_buy = max(sma_20 * 0.98, current_price * 0.93)  # Near 20-day MA
                                else:
                                    tech_buy = current_price * 0.95  # Below current
                                
                                tech_sell = adjusted_target * (result.confidence / 100)
                                
                                # Strategy 4: Support/Resistance based
                                support_level = min(bb_lower.iloc[-1], sma_20 * 0.95)
                                resistance_level = max(bb_upper.iloc[-1], sma_20 * 1.05)
                                
                                support_buy = max(support_level, current_price * 0.92)
                                resistance_sell = min(resistance_level, adjusted_target)
                                
                                # Choose best strategy based on confidence and market conditions
                                if result.confidence >= 80:  # High confidence - more aggressive
                                    suggested_buy = aggressive_buy
                                    suggested_sell = aggressive_sell
                                elif result.confidence >= 70:  # Medium confidence - balanced
                                    suggested_buy = tech_buy
                                    suggested_sell = tech_sell
                                else:  # Lower confidence - more conservative
                                    suggested_buy = conservative_buy
                                    suggested_sell = conservative_sell
                                
                                # Add risk management: stop loss and take profit levels
                                stop_loss = suggested_buy * 0.95  # 5% below buy price
                                take_profit_1 = suggested_buy * 1.05  # 5% profit target
                                take_profit_2 = suggested_sell  # Full target
                                
                            else:  # Bearish
                                # For bearish predictions, suggest different strategies
                                if result.confidence >= 75:  # High confidence bearish
                                    # Suggest shorting or waiting for better entry
                                    suggested_buy = current_price * 0.85  # Wait for significant pullback
                                    suggested_sell = current_price * (1 + (result.prediction * 0.8) / 100)  # 80% of bearish prediction
                                else:
                                    # Lower confidence - suggest waiting
                                    suggested_buy = current_price * 0.90  # Wait for pullback
                                    suggested_sell = current_price * (1 + (result.prediction * 0.6) / 100)  # 60% of bearish prediction
                                
                                # Risk management for bearish positions
                                stop_loss = suggested_buy * 1.05  # 5% above buy price (for shorts)
                                take_profit_1 = suggested_buy * 0.95  # 5% profit target
                                take_profit_2 = suggested_sell  # Full target
                            
                            # Final price validation and adjustment
                            suggested_buy = max(suggested_buy, current_price * 0.80)  # Don't go too low
                            suggested_sell = max(suggested_sell, current_price * 1.01)  # Ensure some upside
                            
                            # Calculate risk/reward ratios
                            risk = abs(current_price - suggested_buy)
                            reward = abs(suggested_sell - suggested_buy)
                            risk_reward_ratio = reward / risk if risk > 0 else 0
                            
                            # Calculate position sizing recommendation
                            if risk_reward_ratio >= 3:
                                position_size = "LARGE"  # 5-10% of portfolio
                            elif risk_reward_ratio >= 2:
                                position_size = "MEDIUM"  # 3-5% of portfolio
                            elif risk_reward_ratio >= 1.5:
                                position_size = "SMALL"  # 1-3% of portfolio
                            else:
                                position_size = "MINIMAL"  # <1% of portfolio
                            
                        except Exception as e:
                            logger.warning(f"Error calculating buy/sell prices for {symbol}: {str(e)}")
                            current_price = None
                            suggested_buy = None
                            suggested_sell = None
                        
                        prediction_data = {
                            'symbol': symbol,
                            'prediction': result.prediction,
                            'confidence': result.confidence,
                            'potential_score': potential_score,
                            'summary': result.summary,
                            'sentiment_summary': result.sentiment_summary,
                            'key_factors': result.key_factors,
                            'technical_score': result.technical_score,
                            'sentiment_score': result.sentiment_score,
                            'fundamental_score': result.fundamental_score,
                            'ml_score': result.ml_score,
                            'market_score': result.market_score,
                            'direction': 'BULLISH' if result.prediction > 0 else 'BEARISH',
                            'current_price': current_price,
                            'suggested_buy': suggested_buy,
                            'suggested_sell': suggested_sell,
                            'stop_loss': stop_loss if 'stop_loss' in locals() else None,
                            'take_profit_1': take_profit_1 if 'take_profit_1' in locals() else None,
                            'take_profit_2': take_profit_2 if 'take_profit_2' in locals() else None,
                            'risk_reward_ratio': risk_reward_ratio if 'risk_reward_ratio' in locals() else 0,
                            'position_size': position_size if 'position_size' in locals() else 'MINIMAL',
                            'technical_factor': technical_factor if 'technical_factor' in locals() else 1.0,
                            'sentiment_factor': sentiment_factor if 'sentiment_factor' in locals() else 1.0,
                            'volume_factor': volume_factor if 'volume_factor' in locals() else 1.0
                        }
                        
                        predictions.append(prediction_data)
                        print(f"✅ {result.prediction:+.2f}% ({result.confidence:.0f}% confidence)")
                    else:
                        print(f"❌ Low confidence ({result.confidence:.0f}%)")
                        
                except Exception as e:
                    print(f"❌ Error: {str(e)}")
                    continue
            
            # Sort by potential score (highest first)
            predictions.sort(key=lambda x: x['potential_score'], reverse=True)
            
            return predictions
            
        except Exception as e:
            logger.error(f"Error getting top predictions: {str(e)}")
            return []
    
    def display_top_5(self, predictions: List[Dict], timeframe: str):
        """Display top 5 predictions in a formatted table with sentiment insights and buy/sell prices"""
        if not predictions:
            print("❌ No predictions found meeting the criteria")
            return
        
        print(f"\n🏆 TOP 5 SHORT-TERM INVESTMENT PICKS ({timeframe})")
        print("=" * 140)
        print(f"{'Rank':<4} {'Symbol':<6} {'Direction':<8} {'Prediction':<12} {'Confidence':<12} {'Risk/Reward':<12} {'Position':<10} {'Summary'}")
        print("-" * 140)
        
        for i, pred in enumerate(predictions[:5], 1):
            direction_emoji = "🚀" if pred['direction'] == 'BULLISH' else "📉"
            direction_text = f"{direction_emoji} {pred['direction']}"
            
            # Format risk/reward and position size
            risk_reward = f"1:{pred['risk_reward_ratio']:.1f}" if pred['risk_reward_ratio'] > 0 else "N/A"
            position_emoji = "🔴" if pred['position_size'] == 'LARGE' else "🟡" if pred['position_size'] == 'MEDIUM' else "🟢" if pred['position_size'] == 'SMALL' else "⚪"
            position_text = f"{position_emoji} {pred['position_size']}"
            
            print(f"{i:<4} {pred['symbol']:<6} {direction_text:<8} {pred['prediction']:+.2f}%{'':<8} "
                  f"{pred['confidence']:.0f}%{'':<8} {risk_reward:<12} {position_text:<10} "
                  f"{pred['summary'][:40]}...")
        
        print("\n" + "=" * 140)
        
        # Display enhanced buy/sell analysis with risk management
        print("\n💰 ENHANCED BUY/SELL ANALYSIS:")
        print("-" * 140)
        
        for i, pred in enumerate(predictions[:5], 1):
            if pred['current_price'] and pred['suggested_buy'] and pred['suggested_sell']:
                current = pred['current_price']
                buy = pred['suggested_buy']
                sell = pred['suggested_sell']
                stop_loss = pred.get('stop_loss')
                take_profit_1 = pred.get('take_profit_1')
                take_profit_2 = pred.get('take_profit_2')
                
                buy_discount = ((current - buy) / current) * 100
                potential_gain = ((sell - buy) / buy) * 100
                risk_reward = pred.get('risk_reward_ratio', 0)
                position_size = pred.get('position_size', 'MINIMAL')
                
                # Position size recommendation
                position_emoji = "🔴" if position_size == 'LARGE' else "🟡" if position_size == 'MEDIUM' else "🟢" if position_size == 'SMALL' else "⚪"
                
                print(f"\n{i}. {pred['symbol']} - {position_emoji} {position_size} POSITION")
                print(f"   📊 Current Price: ${current:.2f}")
                print(f"   🛒 Entry Price: ${buy:.2f} ({buy_discount:+.1f}% from current)")
                print(f"   🎯 Target Price: ${sell:.2f}")
                print(f"   📈 Potential Gain: {potential_gain:+.1f}%")
                print(f"   ⚡ Risk/Reward: 1:{risk_reward:.1f}")
                
                # Risk management levels
                if stop_loss and take_profit_1 and take_profit_2:
                    stop_loss_pct = ((stop_loss - buy) / buy) * 100
                    tp1_pct = ((take_profit_1 - buy) / buy) * 100
                    tp2_pct = ((take_profit_2 - buy) / buy) * 100
                    
                    print(f"   🛡️  Risk Management:")
                    print(f"      • Stop Loss: ${stop_loss:.2f} ({stop_loss_pct:+.1f}%)")
                    print(f"      • Take Profit 1: ${take_profit_1:.2f} ({tp1_pct:+.1f}%)")
                    print(f"      • Take Profit 2: ${take_profit_2:.2f} ({tp2_pct:+.1f}%)")
                
                # Strategy recommendation
                if pred['confidence'] >= 80:
                    strategy = "AGGRESSIVE - High confidence, consider larger position"
                elif pred['confidence'] >= 70:
                    strategy = "BALANCED - Good confidence, standard position size"
                else:
                    strategy = "CONSERVATIVE - Lower confidence, smaller position"
                
                print(f"   🎯 Strategy: {strategy}")
                
                # Market timing
                if pred.get('technical_factor', 1.0) > 1.05:
                    timing = "STRONG TECHNICAL SIGNALS - Good entry timing"
                elif pred.get('sentiment_factor', 1.0) > 1.05:
                    timing = "POSITIVE SENTIMENT - Favorable market conditions"
                else:
                    timing = "NEUTRAL TIMING - Monitor for better entry"
                
                print(f"   ⏰ Timing: {timing}")
        
        print("\n" + "=" * 140)
        
        # Display advanced trading strategies
        print("\n🎯 ADVANCED TRADING STRATEGIES:")
        print("-" * 140)
        
        for i, pred in enumerate(predictions[:5], 1):
            print(f"\n{i}. {pred['symbol']} - Trading Strategy:")
            
            # Entry strategy
            if pred['confidence'] >= 80:
                entry_strategy = "IMMEDIATE ENTRY - High confidence signal, enter now"
            elif pred['confidence'] >= 70:
                entry_strategy = "WAIT FOR PULLBACK - Enter on dips to suggested buy price"
            else:
                entry_strategy = "CAUTIOUS ENTRY - Wait for confirmation signals"
            
            print(f"   🚪 Entry: {entry_strategy}")
            
            # Position management
            if pred.get('risk_reward_ratio', 0) >= 3:
                management = "SCALE IN - Build position gradually on strength"
            elif pred.get('risk_reward_ratio', 0) >= 2:
                management = "STANDARD POSITION - Use suggested position size"
            else:
                management = "SMALL POSITION - Limited risk due to lower R/R ratio"
            
            print(f"   📊 Management: {management}")
            
            # Exit strategy
            if pred['direction'] == 'BULLISH':
                exit_strategy = "TRAILING STOP - Move stop loss up as price rises"
            else:
                exit_strategy = "FIXED TARGETS - Use take profit levels"
            
            print(f"   🚪 Exit: {exit_strategy}")
            
            # Risk management
            risk_level = "HIGH" if pred['confidence'] < 70 else "MEDIUM" if pred['confidence'] < 80 else "LOW"
            print(f"   ⚠️  Risk Level: {risk_level}")
        
        print("\n" + "=" * 140)
        
        # Display sentiment insights for each stock
        print("\n💭 SENTIMENT INSIGHTS FOR TOP PICKS:")
        print("-" * 140)
        
        for i, pred in enumerate(predictions[:5], 1):
            print(f"\n{i}. {pred['symbol']} - Sentiment Analysis:")
            if 'sentiment_summary' in pred and pred['sentiment_summary']:
                # Extract just the decision insights part
                summary_lines = pred['sentiment_summary'].split('\n')
                insights_started = False
                for line in summary_lines:
                    if '🎯 DECISION INSIGHTS:' in line:
                        insights_started = True
                        continue
                    if insights_started and line.strip():
                        print(f"   {line}")
            else:
                print("   • Sentiment analysis not available")
        
        print("\n" + "=" * 140)
    
    def display_detailed_analysis(self, predictions: List[Dict], timeframe: str):
        """Display detailed analysis for top 5 predictions"""
        if not predictions:
            return
        
        print(f"\n📊 DETAILED ANALYSIS - TOP 5 PICKS")
        print("=" * 100)
        
        for i, pred in enumerate(predictions[:5], 1):
            print(f"\n{i}. {pred['symbol']} - {pred['direction']} SIGNAL")
            print("-" * 60)
            print(f"📈 Predicted Change: {pred['prediction']:+.2f}%")
            print(f"🎯 Confidence: {pred['confidence']:.1f}%")
            print(f"⭐ Potential Score: {pred['potential_score']:.2f}")
            print(f"📝 Summary: {pred['summary']}")
            
            # Display enhanced sentiment summary
            if 'sentiment_summary' in pred and pred['sentiment_summary']:
                print(f"\n💭 Sentiment Analysis:")
                print(f"   {pred['sentiment_summary']}")
            
            print(f"\n🔍 Component Scores:")
            print(f"   Technical Analysis: {pred['technical_score']:.1f}")
            print(f"   Market Sentiment: {pred['sentiment_score']:.1f}")
            print(f"   Fundamental Analysis: {pred['fundamental_score']:.1f}")
            print(f"   ML Ensemble: {pred['ml_score']:.1f}")
            print(f"   Market Environment: {pred['market_score']:.1f}")
            
            print(f"\n🎯 Key Factors:")
            for factor in pred['key_factors']:
                print(f"   • {factor}")
            
            print()
    
    def display_risk_analysis(self, predictions: List[Dict]):
        """Display risk analysis for top predictions"""
        if not predictions:
            return
        
        print(f"\n⚠️  RISK ANALYSIS")
        print("=" * 60)
        
        # Calculate risk metrics
        avg_confidence = sum(p['confidence'] for p in predictions[:5]) / 5
        avg_prediction = sum(abs(p['prediction']) for p in predictions[:5]) / 5
        bullish_count = sum(1 for p in predictions[:5] if p['direction'] == 'BULLISH')
        bearish_count = 5 - bullish_count
        
        print(f"📊 Average Confidence: {avg_confidence:.1f}%")
        print(f"📈 Average Prediction Magnitude: {avg_prediction:.2f}%")
        print(f"🚀 Bullish Signals: {bullish_count}")
        print(f"📉 Bearish Signals: {bearish_count}")
        
        # Risk assessment
        if avg_confidence >= 80:
            risk_level = "LOW"
            risk_emoji = "🟢"
        elif avg_confidence >= 60:
            risk_level = "MEDIUM"
            risk_emoji = "🟡"
        else:
            risk_level = "HIGH"
            risk_emoji = "🔴"
        
        print(f"\n{risk_emoji} Overall Risk Level: {risk_level}")
        
        if risk_level == "HIGH":
            print("⚠️  WARNING: High risk predictions. Consider additional research.")
        elif risk_level == "MEDIUM":
            print("⚠️  CAUTION: Medium risk predictions. Monitor closely.")
        else:
            print("✅ Good confidence levels across predictions.")
    
    def display_portfolio_suggestions(self, predictions: List[Dict]):
        """Display enhanced portfolio allocation suggestions with position sizing"""
        if not predictions:
            return
        
        print(f"\n💼 ENHANCED PORTFOLIO ALLOCATION")
        print("=" * 80)
        
        # Get top 5 predictions
        top_5 = predictions[:5]
        
        # Calculate allocation based on confidence, potential, and risk/reward
        total_score = sum(p['potential_score'] * p.get('risk_reward_ratio', 1) for p in top_5)
        
        print("Suggested allocation for $10,000 portfolio:")
        print("-" * 80)
        
        total_allocated = 0
        for i, pred in enumerate(top_5, 1):
            # Weight by potential score and risk/reward ratio
            weighted_score = pred['potential_score'] * pred.get('risk_reward_ratio', 1)
            allocation_pct = (weighted_score / total_score) * 100 if total_score > 0 else 20
            
            # Adjust based on position size recommendation
            position_size = pred.get('position_size', 'MINIMAL')
            if position_size == 'LARGE':
                allocation_pct *= 1.2  # Increase allocation for high R/R
            elif position_size == 'MINIMAL':
                allocation_pct *= 0.5  # Reduce allocation for low R/R
            
            # Cap allocation at 25% per position
            allocation_pct = min(allocation_pct, 25)
            
            allocation_amount = allocation_pct * 100  # $10,000 base
            total_allocated += allocation_amount
            
            position_emoji = "🔴" if position_size == 'LARGE' else "🟡" if position_size == 'MEDIUM' else "🟢" if position_size == 'SMALL' else "⚪"
            
            print(f"{i}. {pred['symbol']:<6} {pred['direction']:<8} {position_emoji} {position_size:<8} "
                  f"${allocation_amount:,.0f} ({allocation_pct:.1f}%)")
        
        # Calculate cash reserve
        cash_reserve = 10000 - total_allocated
        
        print(f"\n💰 Total Allocated: ${total_allocated:,.0f} ({total_allocated/100:.1f}%)")
        print(f"💵 Cash Reserve: ${cash_reserve:,.0f} ({cash_reserve/100:.1f}%)")
        
        # Risk management recommendations
        print(f"\n🛡️  RISK MANAGEMENT RECOMMENDATIONS:")
        print("-" * 80)
        
        high_risk_positions = [p for p in top_5 if p.get('risk_reward_ratio', 0) < 1.5]
        if high_risk_positions:
            print("⚠️  HIGH RISK POSITIONS - Consider reducing allocation:")
            for pred in high_risk_positions:
                print(f"   • {pred['symbol']}: Risk/Reward 1:{pred.get('risk_reward_ratio', 0):.1f}")
        
        low_confidence_positions = [p for p in top_5 if p['confidence'] < 70]
        if low_confidence_positions:
            print("⚠️  LOW CONFIDENCE POSITIONS - Monitor closely:")
            for pred in low_confidence_positions:
                print(f"   • {pred['symbol']}: {pred['confidence']:.0f}% confidence")
        
        print(f"\n💡 PORTFOLIO TIPS:")
        print("   • Never invest more than you can afford to lose")
        print("   • Use stop-loss orders to limit potential losses")
        print("   • Consider scaling into positions gradually")
        print("   • Monitor positions daily and adjust as needed")
        print("   • Keep cash reserves for opportunities")
    
    def run_analysis(self, 
                    category: str = 'sp500',
                    timeframe: str = '5d',
                    min_confidence: float = 60.0,
                    max_stocks: int = 20,
                    min_market_cap: float = 1e9,
                    detailed: bool = False,
                    risk_analysis: bool = True,
                    portfolio: bool = True):
        """Run complete analysis and display results"""
        
        print("🚀 CLI Stock Predictor - Top 5 Short-term Investment Picks")
        print("=" * 80)
        print(f"📅 Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"🎯 Category: {category.upper()}")
        print(f"⏰ Timeframe: {timeframe}")
        print(f"🎯 Minimum Confidence: {min_confidence}%")
        print(f"📊 Max Stocks: {max_stocks}")
        print(f"💰 Min Market Cap: ${min_market_cap/1e9:.1f}B")
        
        # Display market regime information
        print("\n📊 Market Regime Analysis")
        print("-" * 40)
        try:
            market_summary = get_market_summary()
            regime = market_summary.get('regime', 'neutral')
            vix_info = market_summary.get('metrics', {}).get('vix', {})
            sp500_info = market_summary.get('metrics', {}).get('sp500', {})
            
            print(f"🎭 Current Regime: {regime.upper()}")
            if vix_info:
                print(f"📈 VIX: {vix_info.get('current', 'N/A'):.2f} ({vix_info.get('change_1d', 0):+.2f}%)")
            if sp500_info:
                print(f"📊 S&P 500: {sp500_info.get('current', 'N/A'):.2f} ({sp500_info.get('change_1d', 0):+.2f}%)")
                print(f"📊 Volatility: {sp500_info.get('volatility_30d', 'N/A'):.1%}")
            
            # Show regime recommendations
            recommendations = market_summary.get('recommendations', {})
            if recommendations:
                print(f"💡 Focus: {recommendations.get('focus', 'N/A')}")
                print(f"🎯 Suggestions: {', '.join(recommendations.get('suggestions', [])[:2])}")
                
        except Exception as e:
            print(f"⚠️  Could not get market regime: {str(e)}")
        
        print("=" * 80)
        
        # Get predictions
        predictions = self.get_top_predictions(
            category=category,
            timeframe=timeframe,
            min_confidence=min_confidence,
            max_stocks=max_stocks,
            min_market_cap=min_market_cap
        )
        
        if not predictions:
            print("❌ No predictions found. Try lowering the confidence threshold or changing the category.")
            return
        
        # Display results
        self.display_top_5(predictions, timeframe)
        
        if detailed:
            self.display_detailed_analysis(predictions, timeframe)
        
        if risk_analysis:
            self.display_risk_analysis(predictions)
        
        if portfolio:
            self.display_portfolio_suggestions(predictions)
        
        # Final disclaimer
        print(f"\n" + "=" * 80)
        print("🚨 IMPORTANT DISCLAIMER")
        print("=" * 80)
        print("This analysis is for educational purposes only. Stock predictions are inherently uncertain.")
        print("Always conduct your own research and consult with financial advisors.")
        print("Never invest more than you can afford to lose.")
        print("Past performance does not guarantee future results.")
        print("=" * 80)

def main():
    """Main CLI function"""
    parser = argparse.ArgumentParser(
        description="CLI Stock Predictor - Find the top 5 short-term investment opportunities",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python cli_predictor.py                           # Default analysis (S&P 500, 5-day)
  python cli_predictor.py --category tech           # Analyze tech stocks (dynamic discovery)
  python cli_predictor.py --category penny          # Analyze penny stocks
  python cli_predictor.py --timeframe 1d            # 1-day predictions
  python cli_predictor.py --confidence 70           # Minimum 70% confidence
  python cli_predictor.py --detailed                # Show detailed analysis
  python cli_predictor.py --category AAPL,GOOGL,MSFT  # Custom stock list
  python cli_predictor.py --max-stocks 50           # Analyze up to 50 stocks
  python cli_predictor.py --market-cap 5e9          # Only stocks with $5B+ market cap
  python cli_predictor.py --list-categories         # Show available categories
        """
    )
    
    parser.add_argument(
        '--category', '-c',
        default='sp500',
        help='Stock category to analyze (tech, finance, healthcare, energy, consumer, sp500, growth, value, penny) or custom comma-separated list. Uses dynamic discovery for broader market coverage.'
    )
    
    parser.add_argument(
        '--timeframe', '-t',
        default='5d',
        choices=['1d', '5d', '30d', '90d'],
        help='Prediction timeframe (default: 5d)'
    )
    
    parser.add_argument(
        '--confidence', '-conf',
        type=float,
        default=60.0,
        help='Minimum confidence threshold (0-100, default: 60.0)'
    )
    
    parser.add_argument(
        '--market-cap', '-mc',
        type=float,
        default=1e9,
        help='Minimum market cap in USD (default: 1e9 = $1B)'
    )
    
    parser.add_argument(
        '--detailed', '-d',
        action='store_true',
        help='Show detailed analysis for each prediction'
    )
    
    parser.add_argument(
        '--no-risk',
        action='store_true',
        help='Skip risk analysis'
    )
    
    parser.add_argument(
        '--no-portfolio',
        action='store_true',
        help='Skip portfolio suggestions'
    )
    
    parser.add_argument(
        '--list-categories',
        action='store_true',
        help='List available stock categories'
    )
    
    parser.add_argument(
        '--max-stocks',
        type=int,
        default=20,
        help='Maximum number of stocks to analyze (default: 20)'
    )
    
    args = parser.parse_args()
    
    # List categories if requested
    if args.list_categories:
        print("📋 Available Stock Categories:")
        print("-" * 40)
        categories = {
            'tech': 'Technology stocks (dynamic discovery)',
            'finance': 'Financial stocks (dynamic discovery)',
            'healthcare': 'Healthcare stocks (dynamic discovery)',
            'energy': 'Energy stocks (dynamic discovery)',
            'consumer': 'Consumer stocks (dynamic discovery)',
            'sp500': 'S&P 500 top stocks (dynamic discovery)',
            'growth': 'Growth stocks (dynamic discovery)',
            'value': 'Value stocks (dynamic discovery)',
            'penny': 'Penny stocks (dynamic discovery)'
        }
        
        for cat, desc in categories.items():
            print(f"{cat:<12} - {desc}")
        
        print("\n💡 You can also provide a custom comma-separated list:")
        print("   --category AAPL,GOOGL,MSFT,TSLA,AMZN")
        print("\n🔍 Dynamic Discovery Features:")
        print("   • Searches through broader market categories")
        print("   • Filters by market cap (use --market-cap)")
        print("   • Adjustable stock count (use --max-stocks)")
        print("   • Falls back to curated lists if needed")
        return
    
    # Validate confidence
    if not 0 <= args.confidence <= 100:
        print("❌ Error: Confidence must be between 0 and 100")
        sys.exit(1)
    
    # Create CLI predictor and run analysis
    cli = CLIPredictor()
    
    try:
        cli.run_analysis(
            category=args.category,
            timeframe=args.timeframe,
            min_confidence=args.confidence,
            max_stocks=args.max_stocks,
            min_market_cap=args.market_cap,
            detailed=args.detailed,
            risk_analysis=not args.no_risk,
            portfolio=not args.no_portfolio
        )
    except KeyboardInterrupt:
        print("\n\n⏹️  Analysis interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error running analysis: {str(e)}")
        logger.error(f"CLI error: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main() 
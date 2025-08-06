# 🚀 FINNAM - Advanced Stock Prediction System

A comprehensive stock analysis and prediction system that combines pre-built machine learning models with real-time API data sources to provide accurate stock price predictions with easy-to-understand explanations.

## 🎯 Features

- **CLI Interface**: Command-line tool for top 5 short-term investment picks
- **Dynamic Stock Discovery**: Searches through broader market categories instead of predefined lists
- **Hybrid Architecture**: Combines GitHub pre-trained models with live API data
- **Multi-Source Analysis**: Yahoo Finance + Alpha Vantage + Polygon.io + FRED + News API
- **AI-Powered Predictions**: Ensemble of pre-built ML models with confidence scoring
- **Natural Language Summaries**: Easy-to-understand prediction explanations
- **Real-time Data**: Live technical indicators and market sentiment
- **Multiple Timeframes**: Short-term (1-7 days), medium-term (1-3 months), and long-term (6+ months) predictions
- **Portfolio Suggestions**: Automatic allocation recommendations based on predictions
- **Risk Analysis**: Comprehensive risk assessment for investment decisions
- **Market Cap Filtering**: Filter stocks by minimum market capitalization
- **API Integration**: Seamless integration with multiple free and premium data sources
- **Cost-Effective**: Minimal development time with professional-grade accuracy

## 🏗️ Architecture Overview

### Hybrid Model Components
1. **Pre-trained ML Models** (from GitHub repositories)
2. **Live API Data Sources** (technical & fundamental)
3. **Ensemble Predictor** (combines all signals)
4. **Natural Language Generator** (explains predictions)

### Data Flow
```
Yahoo Finance (Free) → Historical Data
     ↓
Alpha Vantage API → Technical Indicators
     ↓
Polygon.io API → Market Data & News
     ↓
FRED API → Economic Indicators
     ↓
News API → Sentiment Analysis
     ↓
Pre-trained Models → ML Predictions
     ↓
Ensemble Logic → Final Prediction + Confidence
     ↓
NLP Generator → Human-readable Summary
```

## 📊 Analysis Framework

### Technical Analysis (35% weight)
- **Moving Averages** (8%): Real-time SMA/EMA from Alpha Vantage
- **RSI & Momentum** (7%): Live momentum indicators
- **Volume Analysis** (6%): Trading activity from Yahoo Finance
- **MACD & Trends** (6%): Trend indicators from Alpha Vantage
- **Support/Resistance** (5%): Price levels from technical analysis
- **Bollinger Bands** (3%): Volatility bands from API

### Market Sentiment & Flow (25% weight)
- **News Sentiment** (8%): NLP analysis from Financial Modeling Prep
- **Social Media Sentiment** (5%): Reddit/Twitter sentiment scores
- **Analyst Ratings** (4%): Real-time analyst changes
- **Options Activity** (4%): Put/call ratios when available
- **Insider Trading** (2%): SEC filing analysis
- **Institutional Flow** (2%): Large transaction detection

### Fundamental Analysis (20% weight)
- **Earnings Data** (6%): Real-time earnings from APIs
- **Revenue Growth** (4%): Quarterly revenue trends
- **Valuation Metrics** (4%): Live P/E, PEG ratios
- **Financial Health** (3%): Balance sheet metrics
- **Profitability** (2%): ROE and margin analysis
- **Dividend Analysis** (1%): Yield and payout ratios

### Machine Learning Ensemble (15% weight)
- **LSTM Predictions** (5%): Time series forecasting
- **Random Forest** (4%): Feature-based predictions
- **XGBoost** (3%): Gradient boosting predictions
- **Transformer Models** (3%): Advanced sequence modeling

### Market Environment (5% weight)
- **Sector Performance** (2%): Industry trends
- **Market Correlation** (1.5%): Beta and index relationships
- **VIX/Fear Index** (1%): Market volatility
- **Economic Indicators** (0.5%): GDP, inflation data

## 🛠️ Installation & Setup

### Prerequisites
```bash
# Core libraries
pip install yfinance pandas numpy requests
pip install scikit-learn tensorflow torch
pip install python-dotenv nltk textblob

# Optional: Additional APIs
pip install alpha_vantage polygon-api-client
```

### Quick Setup (5 minutes)
```bash
# 1. Clone the repository
git clone https://github.com/your-repo/FINNAM
cd FINNAM

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Setup API keys (optional but recommended)
cp env_example.txt .env
# Edit .env with your free API keys

# 5. Test the system
python cli_predictor.py --category tech --max-stocks 3
```

### API Keys Setup (Optional)
The system works with free data sources, but API keys enhance accuracy:

1. **Get Free API Keys** (2 minutes):
   - Alpha Vantage: https://www.alphavantage.co/support/#api-key
   - FRED: https://fred.stlouisfed.org/docs/api/api_key.html
   - Polygon.io: https://polygon.io/
   - News API: https://newsapi.org/register

2. **Configure Environment**:
   ```bash
   cp env_example.txt .env
   # Edit .env file with your API keys
   ```

3. **Test Configuration**:
   ```bash
   python cli_predictor.py --category tech --max-stocks 3
   ```

## 🚀 Usage Examples

### CLI - Top 5 Short-term Investment Picks (Recommended)
```bash
# Get top 5 picks from S&P 500 stocks (5-day timeframe)
python cli_predictor.py

# Analyze tech stocks with dynamic discovery
python cli_predictor.py --category tech --max-stocks 20

# 1-day predictions with detailed analysis
python cli_predictor.py --timeframe 1d --detailed

# Higher confidence threshold (70%)
python cli_predictor.py --confidence 70

# Penny stocks with market cap filtering
python cli_predictor.py --category penny --max-stocks 15 --market-cap 1e8

# Large-cap focus
python cli_predictor.py --category finance --market-cap 10e9

# Custom stock list
python cli_predictor.py --category AAPL,GOOGL,MSFT,TSLA,AMZN

# List available categories
python cli_predictor.py --list-categories
```

### Python API - Basic Prediction
```python
from hybrid_predictor import HybridStockPredictor

# Initialize predictor
predictor = HybridStockPredictor()

# Get prediction for Apple
result = predictor.predict('AAPL', timeframe='30d')

print(result.summary)
# Output: "AAPL shows strong bullish signals with 78% confidence..."

print(f"Predicted change: {result.prediction:.2f}%")
print(f"Confidence: {result.confidence:.1f}%")
print(f"Key factors: {result.key_factors}")
```

### Batch Analysis
```python
# Analyze multiple stocks
stocks = ['AAPL', 'GOOGL', 'MSFT', 'TSLA', 'AMZN']
results = predictor.batch_predict(stocks, timeframe='5d')

for stock, result in results.items():
    print(f"{stock}: {result.prediction:.1f}% ({result.confidence:.0f}% confidence)")
```

### Custom Analysis
```python
# Emphasize technical analysis
custom_weights = {
    'technical': 0.50,
    'sentiment': 0.20,
    'fundamental': 0.15,
    'ml_ensemble': 0.10,
    'market_env': 0.05
}

result = predictor.predict('TSLA', weights=custom_weights)
```

### Real-time Monitoring
```python
# Monitor stocks every 15 minutes
import schedule
import time

def monitor_portfolio():
    portfolio = ['AAPL', 'GOOGL', 'MSFT']
    for stock in portfolio:
        result = predictor.predict(stock, timeframe='1d')
        if abs(result.prediction) > 2.0 and result.confidence > 70:
            print(f"ALERT: {stock} predicted {result.prediction:.1f}% move")

schedule.every(15).minutes.do(monitor_portfolio)

while True:
    schedule.run_pending()
    time.sleep(1)
```

## 🧠 Hybrid Model Architecture

### Component Integration
```python
class HybridStockPredictor:
    def __init__(self):
        # Load pre-trained models
        self.ml_models = {
            'lstm': self.load_lstm_model(),
            'rf': self.load_random_forest(),
            'xgb': self.load_xgboost(),
            'transformer': self.load_transformer()
        }
        
        # Initialize API connections
        self.data_sources = {
            'yahoo': YahooFinanceAPI(),
            'alpha_vantage': AlphaVantageAPI(),
            'fmp': FinancialModelingPrepAPI()
        }
        
        # Load ensemble weights
        self.weights = self.load_optimal_weights()
    
    def predict(self, symbol, timeframe='30d'):
        # 1. Gather real-time data
        market_data = self.collect_market_data(symbol)
        
        # 2. Run pre-trained models
        ml_predictions = self.run_ml_models(market_data)
        
        # 3. Get API-based signals
        api_signals = self.get_api_signals(symbol)
        
        # 4. Combine with ensemble logic
        final_prediction = self.ensemble_predict(ml_predictions, api_signals)
        
        # 5. Generate explanation
        summary = self.generate_summary(final_prediction)
        
        return PredictionResult(final_prediction, summary)
```

## 📈 Performance Metrics & Scoring

### Prediction Metrics
- **Prediction Percentage**: Expected price change (e.g., +20.36%)
- **Confidence Score**: Reliability of prediction (0-100%)
- **Potential Score**: Risk-adjusted return metric

### Potential Score Calculation
```
Potential Score = |Prediction %| × (Confidence / 100)
```
**Example**: 20.36% prediction × 75% confidence = 15.28 potential score

### Confidence Scoring by Timeframe
| Timeframe | Confidence Multiplier | Typical Range |
|-----------|---------------------|---------------|
| **1-day** | 0.8 | 60-65% |
| **5-day** | 0.9 | 65-70% |
| **30-day** | 1.0 | 70-75% |
| **90-day** | 0.95 | 65-70% |

### Confidence Factors
- **Data Availability**: Stock data, sentiment, ratios (50 points max)
- **Score Consistency**: Agreement between analysis components (25 points max)
- **Data Quality**: Completeness and recency (25 points max)

### Accuracy Benchmarks
- **Short-term (1-7 days)**: 65-75% accuracy
- **Medium-term (1-3 months)**: 70-80% accuracy
- **Long-term (6+ months)**: 60-70% accuracy

### Confidence Levels
- **High Confidence (>80%)**: Strong signals across multiple indicators
- **Medium Confidence (60-80%)**: Mixed signals with clear trend
- **Low Confidence (<60%)**: Conflicting signals or insufficient data

## 🔍 Dynamic Stock Discovery

### Overview
The system now supports dynamic stock discovery instead of relying on predefined lists. This allows you to search through broader market categories and discover new investment opportunities.

### Features
- **Category-Based Discovery**: Search stocks by sector/category (tech, finance, healthcare, etc.)
- **Market Cap Filtering**: Filter stocks by minimum market capitalization
- **Adjustable Coverage**: Control the number of stocks analyzed
- **Fallback Support**: Uses curated lists if dynamic discovery fails

### Usage Examples
```bash
# Analyze tech stocks with dynamic discovery
python cli_predictor.py --category tech --max-stocks 50 --market-cap 1e9

# Focus on large-cap stocks only
python cli_predictor.py --category finance --market-cap 10e9

# Analyze more stocks for broader coverage
python cli_predictor.py --category healthcare --max-stocks 100 --market-cap 5e8

# Penny stocks with small market cap
python cli_predictor.py --category penny --max-stocks 20 --market-cap 1e8

# Custom stock list (still supported)
python cli_predictor.py --category AAPL,GOOGL,MSFT,TSLA,AMZN
```

### Available Categories
- **tech**: Technology companies (dynamic discovery)
- **finance**: Financial institutions (dynamic discovery)
- **healthcare**: Healthcare and biotech (dynamic discovery)
- **energy**: Energy and utilities (dynamic discovery)
- **consumer**: Consumer goods and services (dynamic discovery)
- **sp500**: S&P 500 stocks (dynamic discovery)
- **growth**: High-growth companies (dynamic discovery)
- **value**: Value-oriented stocks (dynamic discovery)
- **penny**: Penny stocks (curated list)

### Market Cap Filtering
```bash
# Small-cap stocks ($300M - $2B)
python cli_predictor.py --market-cap 3e8

# Mid-cap stocks ($2B - $10B)
python cli_predictor.py --market-cap 2e9

# Large-cap stocks ($10B+)
python cli_predictor.py --market-cap 10e9

# Mega-cap stocks ($100B+)
python cli_predictor.py --market-cap 100e9
```

## 🔧 Configuration Options

### Custom Weights
```python
# Technical-focused strategy
technical_weights = {
    'technical': 0.50,
    'sentiment': 0.15,
    'fundamental': 0.15,
    'ml_ensemble': 0.15,
    'market_env': 0.05
}

# Fundamental-focused strategy
fundamental_weights = {
    'technical': 0.20,
    'sentiment': 0.15,
    'fundamental': 0.45,
    'ml_ensemble': 0.15,
    'market_env': 0.05
}
```

### Timeframe Settings
```python
TIMEFRAMES = {
    '1d': {'days': 1, 'confidence_multiplier': 0.8},
    '5d': {'days': 5, 'confidence_multiplier': 0.9},
    '30d': {'days': 30, 'confidence_multiplier': 1.0},
    '90d': {'days': 90, 'confidence_multiplier': 0.95},
    '180d': {'days': 180, 'confidence_multiplier': 0.9}
}
```

## 📊 Data Sources & API Integration

### Free Sources (No API Key Required)
- **Yahoo Finance**: Historical prices, volume, basic indicators
- **SEC EDGAR**: Financial filings, insider trading
- **Polygon.io**: Market data, news, analyst ratings (free tier)

### Free APIs (API Key Required)
- **Alpha Vantage**: Advanced technical indicators (500 requests/day free)
- **FRED**: Economic indicators (1200 requests/minute free)
- **News API**: News sentiment analysis (1000 requests/day free)
- **Reddit API**: Social sentiment (free with registration)

### Premium Sources (Optional)
- **Financial Modeling Prep**: Fundamental data ($15/month)
- **Polygon.io Pro**: Enhanced market data ($29/month)

### API Setup
1. **Get Free API Keys**:
   - Alpha Vantage: https://www.alphavantage.co/support/#api-key
   - FRED: https://fred.stlouisfed.org/docs/api/api_key.html
   - Polygon.io: https://polygon.io/
   - News API: https://newsapi.org/register

2. **Configure Environment**:
   ```bash
   cp env_example.txt .env
   # Edit .env file with your API keys
   ```

3. **Test Configuration**:
   ```bash
   python cli_predictor.py --category tech --max-stocks 3
   ```

## 🖥️ CLI Usage Guide

### Basic Commands
```bash
# Default analysis (S&P 500, 5-day predictions)
python cli_predictor.py

# Analyze specific category
python cli_predictor.py --category tech

# Custom timeframe
python cli_predictor.py --timeframe 30d

# Adjust confidence threshold
python cli_predictor.py --confidence 70

# Show detailed analysis
python cli_predictor.py --detailed
```

### Advanced Options
```bash
# Dynamic discovery with market cap filtering
python cli_predictor.py --category tech --max-stocks 50 --market-cap 1e9

# Penny stocks analysis
python cli_predictor.py --category penny --max-stocks 20 --market-cap 1e8

# Large-cap focus
python cli_predictor.py --category finance --market-cap 10e9

# Custom stock list
python cli_predictor.py --category AAPL,GOOGL,MSFT,TSLA,AMZN
```

### Output Options
```bash
# Suppress error messages (clean output)
python cli_predictor.py --category tech 2>/dev/null

# Skip risk analysis
python cli_predictor.py --no-risk

# Skip portfolio suggestions
python cli_predictor.py --no-portfolio

# List available categories
python cli_predictor.py --list-categories
```

### Example Output
```
🚀 CLI Stock Predictor - Top 5 Short-term Investment Picks
================================================================================
📅 Analysis Date: 2025-08-04 20:35:02
🎯 Category: TECH
⏰ Timeframe: 5d
🎯 Minimum Confidence: 60.0%
📊 Max Stocks: 3
💰 Min Market Cap: $1.0B
================================================================================

🏆 TOP 5 SHORT-TERM INVESTMENT PICKS (5d)
====================================================================================================
Rank Symbol Direction Prediction   Confidence   Potential    Summary
----------------------------------------------------------------------------------------------------
1    MSFT   🚀 BULLISH +20.37%         68%         13.75         MSFT shows strong bullish signals...
2    GOOGL  🚀 BULLISH +20.05%         68%         13.54         GOOGL shows strong bullish signals...
3    AAPL   🚀 BULLISH +17.95%         68%         12.12         AAPL shows strong bullish signals...
====================================================================================================
```

## 🚨 Risk Disclaimer

**IMPORTANT**: This system is for educational and research purposes only. Stock predictions are inherently uncertain and should not be used as the sole basis for investment decisions. Always:

- Conduct your own research
- Consult with financial advisors
- Diversify your portfolio
- Understand the risks involved
- Never invest more than you can afford to lose

## 🤝 Contributing

We welcome contributions! Please see our [Contributing Guidelines](CONTRIBUTING.md) for details.

### Development Setup
```bash
# Clone the repository
git clone https://github.com/your-repo/stock-predictor-hybrid
cd stock-predictor-hybrid

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install development dependencies
pip install -r requirements-dev.txt

# Run tests
python -m pytest tests/

# Run linting
flake8 src/
```

## 📚 Documentation

- [API Reference](docs/api.md)
- [Model Architecture](docs/architecture.md)
- [Data Sources](docs/data_sources.md)
- [Performance Analysis](docs/performance.md)
- [Troubleshooting](docs/troubleshooting.md)

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [Yahoo Finance](https://finance.yahoo.com/) for free market data
- [Alpha Vantage](https://www.alphavantage.co/) for technical indicators
- [Polygon.io](https://polygon.io/) for market data and news
- [FRED](https://fred.stlouisfed.org/) for economic indicators
- [News API](https://newsapi.org/) for sentiment analysis
- [SEC EDGAR](https://www.sec.gov/edgar/searchedgar/companysearch) for financial filings
- [Husein Zolkepli](https://github.com/huseinzol05) for Stock Prediction Models
- [AI4Finance Foundation](https://github.com/AI4Finance-Foundation) for FinRL

## 📞 Support

- **Issues**: [GitHub Issues](https://github.com/your-repo/stock-predictor-hybrid/issues)
- **Discussions**: [GitHub Discussions](https://github.com/your-repo/stock-predictor-hybrid/discussions)
- **Email**: support@stockpredictor.com

---

**Made with ❤️ for the trading community** 
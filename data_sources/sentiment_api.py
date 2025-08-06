"""
Sentiment Analysis API Wrapper
Provides news and social media sentiment analysis
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
import time
from typing import Dict, List, Optional, Tuple
from textblob import TextBlob
import nltk
from config import API_KEYS

logger = logging.getLogger(__name__)

class SentimentAPI:
    """Sentiment analysis API wrapper for news and social media"""
    
    def __init__(self):
        self.news_api_key = API_KEYS.get('news_api', '')
        self.reddit_client_id = API_KEYS.get('reddit_client_id', '')
        self.reddit_client_secret = API_KEYS.get('reddit_client_secret', '')
        self.reddit_user_agent = API_KEYS.get('reddit_user_agent', 'StockPredictor/1.0')
        
        # Download NLTK data if not available
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt')
        
        try:
            nltk.data.find('corpora/vader_lexicon')
        except LookupError:
            nltk.download('vader_lexicon')
    
    def analyze_text_sentiment(self, text: str) -> Dict:
        """
        Analyze sentiment of text using TextBlob
        
        Args:
            text: Text to analyze
            
        Returns:
            Dictionary with sentiment scores
        """
        try:
            blob = TextBlob(text)
            
            # TextBlob sentiment (polarity: -1 to 1, subjectivity: 0 to 1)
            polarity = blob.sentiment.polarity
            subjectivity = blob.sentiment.subjectivity
            
            # Convert to percentage
            sentiment_score = (polarity + 1) * 50  # Convert -1,1 to 0,100
            
            return {
                'polarity': polarity,
                'subjectivity': subjectivity,
                'sentiment_score': sentiment_score,
                'sentiment_label': self._get_sentiment_label(sentiment_score)
            }
            
        except Exception as e:
            logger.error(f"Error analyzing text sentiment: {str(e)}")
            return {
                'polarity': 0,
                'subjectivity': 0,
                'sentiment_score': 50,
                'sentiment_label': 'neutral'
            }
    
    def _get_sentiment_label(self, score: float) -> str:
        """
        Convert sentiment score to label
        
        Args:
            score: Sentiment score (0-100)
            
        Returns:
            Sentiment label
        """
        if score >= 70:
            return 'very_positive'
        elif score >= 60:
            return 'positive'
        elif score >= 45:
            return 'neutral'
        elif score >= 30:
            return 'negative'
        else:
            return 'very_negative'
    
    def get_news_sentiment(self, symbol: str, days: int = 7) -> Dict:
        """
        Get news sentiment for a stock symbol
        
        Args:
            symbol: Stock symbol
            days: Number of days to look back
            
        Returns:
            Dictionary with news sentiment data
        """
        try:
            if not self.news_api_key:
                logger.warning("News API key not provided. Using mock data.")
                return self._get_mock_news_sentiment(symbol)
            
            # News API endpoint
            url = "https://newsapi.org/v2/everything"
            
            # Calculate date range
            end_date = datetime.now()
            start_date = end_date - timedelta(days=days)
            
            params = {
                'q': f'"{symbol}" OR "{symbol} stock" OR "{symbol} shares"',
                'from': start_date.strftime('%Y-%m-%d'),
                'to': end_date.strftime('%Y-%m-%d'),
                'language': 'en',
                'sortBy': 'publishedAt',
                'apiKey': self.news_api_key,
                'pageSize': 100
            }
            
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            
            data = response.json()
            
            if data['status'] != 'ok':
                logger.error(f"News API error: {data.get('message', 'Unknown error')}")
                return {}
            
            articles = data.get('articles', [])
            
            if not articles:
                return {
                    'symbol': symbol,
                    'avg_sentiment': 50,
                    'sentiment_count': 0,
                    'positive_ratio': 0.5,
                    'articles_analyzed': 0
                }
            
            # Analyze sentiment for each article
            sentiments = []
            positive_count = 0
            
            for article in articles:
                title = article.get('title', '')
                description = article.get('description', '')
                content = article.get('content', '')
                
                # Combine text for analysis
                text = f"{title} {description} {content}"
                
                if text.strip():
                    sentiment = self.analyze_text_sentiment(text)
                    sentiments.append(sentiment['sentiment_score'])
                    
                    if sentiment['sentiment_score'] > 55:
                        positive_count += 1
            
            if not sentiments:
                return {
                    'symbol': symbol,
                    'avg_sentiment': 50,
                    'sentiment_count': 0,
                    'positive_ratio': 0.5,
                    'articles_analyzed': len(articles)
                }
            
            avg_sentiment = np.mean(sentiments)
            positive_ratio = positive_count / len(sentiments)
            
            return {
                'symbol': symbol,
                'avg_sentiment': avg_sentiment,
                'sentiment_count': len(sentiments),
                'positive_ratio': positive_ratio,
                'articles_analyzed': len(articles),
                'sentiment_std': np.std(sentiments),
                'timestamp': datetime.now()
            }
            
        except Exception as e:
            logger.error(f"Error getting news sentiment for {symbol}: {str(e)}")
            return {}
    
    def get_reddit_sentiment(self, symbol: str, subreddits: List[str] = None) -> Dict:
        """
        Get Reddit sentiment for a stock symbol
        
        Args:
            symbol: Stock symbol
            subreddits: List of subreddits to search
            
        Returns:
            Dictionary with Reddit sentiment data
        """
        try:
            if not self.reddit_client_id or not self.reddit_client_secret:
                logger.warning("Reddit API credentials not provided. Using mock data.")
                return self._get_mock_reddit_sentiment(symbol)
            
            if subreddits is None:
                subreddits = ['stocks', 'investing', 'wallstreetbets', 'StockMarket']
            
            # Reddit API authentication (using client credentials flow)
            auth = requests.auth.HTTPBasicAuth(self.reddit_client_id, self.reddit_client_secret)
            data = {
                'grant_type': 'client_credentials'
            }
            
            headers = {'User-Agent': self.reddit_user_agent}
            
            # Get access token
            response = requests.post('https://www.reddit.com/api/v1/access_token', 
                                   auth=auth, data=data, headers=headers)
            
            if response.status_code != 200:
                logger.error(f"Failed to authenticate with Reddit API: {response.status_code}")
                return self._get_mock_reddit_sentiment(symbol)
            
            try:
                token = response.json()['access_token']
                headers['Authorization'] = f'bearer {token}'
            except KeyError as e:
                logger.error(f"Failed to get access token from Reddit API response: {e}")
                return self._get_mock_reddit_sentiment(symbol)
            
            # Search for posts about the symbol
            all_posts = []
            
            for subreddit in subreddits:
                try:
                    url = f"https://oauth.reddit.com/r/{subreddit}/search"
                    params = {
                        'q': symbol,
                        't': 'week',
                        'sort': 'hot',
                        'limit': 25
                    }
                    
                    response = requests.get(url, headers=headers, params=params, timeout=30)
                    response.raise_for_status()
                    
                    data = response.json()
                    posts = data['data']['children']
                    
                    for post in posts:
                        post_data = post['data']
                        all_posts.append({
                            'title': post_data.get('title', ''),
                            'selftext': post_data.get('selftext', ''),
                            'score': post_data.get('score', 0),
                            'num_comments': post_data.get('num_comments', 0),
                            'subreddit': subreddit
                        })
                        
                except Exception as e:
                    logger.warning(f"Error fetching from r/{subreddit}: {str(e)}")
                    continue
            
            if not all_posts:
                return {
                    'symbol': symbol,
                    'avg_sentiment': 50,
                    'sentiment_count': 0,
                    'positive_ratio': 0.5,
                    'posts_analyzed': 0
                }
            
            # Analyze sentiment for each post
            sentiments = []
            positive_count = 0
            
            for post in all_posts:
                title = post['title']
                text = post['selftext']
                
                combined_text = f"{title} {text}"
                
                if combined_text.strip():
                    sentiment = self.analyze_text_sentiment(combined_text)
                    sentiments.append(sentiment['sentiment_score'])
                    
                    if sentiment['sentiment_score'] > 55:
                        positive_count += 1
            
            if not sentiments:
                return {
                    'symbol': symbol,
                    'avg_sentiment': 50,
                    'sentiment_count': 0,
                    'positive_ratio': 0.5,
                    'posts_analyzed': len(all_posts)
                }
            
            avg_sentiment = np.mean(sentiments)
            positive_ratio = positive_count / len(sentiments)
            
            return {
                'symbol': symbol,
                'avg_sentiment': avg_sentiment,
                'sentiment_count': len(sentiments),
                'positive_ratio': positive_ratio,
                'posts_analyzed': len(all_posts),
                'sentiment_std': np.std(sentiments),
                'timestamp': datetime.now()
            }
            
        except Exception as e:
            logger.error(f"Error getting Reddit sentiment for {symbol}: {str(e)}")
            return self._get_mock_reddit_sentiment(symbol)
    
    def _get_mock_news_sentiment(self, symbol: str) -> Dict:
        """
        Get mock news sentiment data for testing
        
        Args:
            symbol: Stock symbol
            
        Returns:
            Mock sentiment data
        """
        # Generate realistic mock data
        np.random.seed(hash(symbol) % 2**32)
        
        avg_sentiment = np.random.normal(55, 15)
        avg_sentiment = max(0, min(100, avg_sentiment))
        
        positive_ratio = np.random.beta(2, 2)
        
        return {
            'symbol': symbol,
            'avg_sentiment': avg_sentiment,
            'sentiment_count': np.random.randint(10, 50),
            'positive_ratio': positive_ratio,
            'articles_analyzed': np.random.randint(20, 100),
            'sentiment_std': np.random.uniform(10, 25),
            'timestamp': datetime.now(),
            'source': 'mock'
        }
    
    def _get_mock_reddit_sentiment(self, symbol: str) -> Dict:
        """
        Get mock Reddit sentiment data for testing
        
        Args:
            symbol: Stock symbol
            
        Returns:
            Mock sentiment data
        """
        # Generate realistic mock data
        np.random.seed(hash(symbol + 'reddit') % 2**32)
        
        avg_sentiment = np.random.normal(52, 18)
        avg_sentiment = max(0, min(100, avg_sentiment))
        
        positive_ratio = np.random.beta(1.5, 2.5)
        
        return {
            'symbol': symbol,
            'avg_sentiment': avg_sentiment,
            'sentiment_count': np.random.randint(5, 30),
            'positive_ratio': positive_ratio,
            'posts_analyzed': np.random.randint(10, 50),
            'sentiment_std': np.random.uniform(15, 30),
            'timestamp': datetime.now(),
            'source': 'mock'
        }
    
    def get_combined_sentiment(self, symbol: str) -> Dict:
        """
        Get combined sentiment from multiple sources
        
        Args:
            symbol: Stock symbol
            
        Returns:
            Dictionary with combined sentiment data
        """
        try:
            # Get sentiment from different sources
            news_sentiment = self.get_news_sentiment(symbol)
            reddit_sentiment = self.get_reddit_sentiment(symbol)
            
            # Combine sentiment scores
            sentiments = []
            weights = []
            
            if news_sentiment and news_sentiment.get('sentiment_count', 0) > 0:
                sentiments.append(news_sentiment['avg_sentiment'])
                weights.append(news_sentiment['sentiment_count'])
            
            if reddit_sentiment and reddit_sentiment.get('sentiment_count', 0) > 0:
                sentiments.append(reddit_sentiment['avg_sentiment'])
                weights.append(reddit_sentiment['sentiment_count'])
            
            if not sentiments:
                return {
                    'symbol': symbol,
                    'combined_sentiment': 50,
                    'sentiment_confidence': 0,
                    'sources': 0,
                    'timestamp': datetime.now()
                }
            
            # Calculate weighted average
            total_weight = sum(weights)
            combined_sentiment = sum(s * w for s, w in zip(sentiments, weights)) / total_weight
            
            # Calculate confidence based on number of sources and data points
            total_data_points = sum(weights)
            confidence = min(100, total_data_points / 10)  # Scale confidence
            
            return {
                'symbol': symbol,
                'combined_sentiment': combined_sentiment,
                'sentiment_confidence': confidence,
                'sources': len(sentiments),
                'news_sentiment': news_sentiment,
                'reddit_sentiment': reddit_sentiment,
                'timestamp': datetime.now()
            }
            
        except Exception as e:
            logger.error(f"Error getting combined sentiment for {symbol}: {str(e)}")
            return {} 
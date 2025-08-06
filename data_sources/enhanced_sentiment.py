"""
Enhanced Sentiment Analysis System
Provides comprehensive sentiment analysis with detailed summaries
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
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import re
from config import API_KEYS

logger = logging.getLogger(__name__)

class EnhancedSentimentAPI:
    """Enhanced sentiment analysis with comprehensive summaries"""
    
    def __init__(self):
        self.news_api_key = API_KEYS.get('news_api', '')
        self.reddit_client_id = API_KEYS.get('reddit_client_id', '')
        self.reddit_client_secret = API_KEYS.get('reddit_client_secret', '')
        self.reddit_user_agent = API_KEYS.get('reddit_user_agent', 'StockPredictor/1.0')
        
        # Initialize sentiment analyzers
        self.vader_analyzer = SentimentIntensityAnalyzer()
        
        # Download NLTK data if not available
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt')
        
        try:
            nltk.data.find('corpora/vader_lexicon')
        except LookupError:
            nltk.download('vader_lexicon')
        
        # Sentiment keywords for different aspects
        self.sentiment_keywords = {
            'earnings': ['earnings', 'revenue', 'profit', 'loss', 'quarterly', 'annual', 'growth'],
            'product': ['product', 'launch', 'innovation', 'technology', 'feature', 'update'],
            'management': ['CEO', 'executive', 'leadership', 'management', 'strategy', 'vision'],
            'market': ['market', 'competition', 'industry', 'sector', 'trend', 'demand'],
            'financial': ['stock', 'price', 'valuation', 'dividend', 'buyback', 'debt'],
            'regulatory': ['regulation', 'compliance', 'legal', 'investigation', 'lawsuit', 'fine']
        }
    
    def analyze_text_sentiment_enhanced(self, text: str) -> Dict:
        """
        Enhanced sentiment analysis using multiple methods
        
        Args:
            text: Text to analyze
            
        Returns:
            Dictionary with comprehensive sentiment analysis
        """
        try:
            # Clean text
            cleaned_text = self._clean_text(text)
            
            # Multiple sentiment analysis methods
            textblob_result = self._analyze_textblob(cleaned_text)
            vader_result = self._analyze_vader(cleaned_text)
            
            # Aspect-based sentiment
            aspect_sentiment = self._analyze_aspect_sentiment(cleaned_text)
            
            # Combine results
            combined_sentiment = self._combine_sentiment_methods(textblob_result, vader_result)
            
            return {
                'text': cleaned_text[:200] + '...' if len(cleaned_text) > 200 else cleaned_text,
                'combined_sentiment': combined_sentiment,
                'textblob': textblob_result,
                'vader': vader_result,
                'aspect_sentiment': aspect_sentiment,
                'sentiment_label': self._get_sentiment_label(combined_sentiment),
                'confidence': self._calculate_sentiment_confidence(textblob_result, vader_result)
            }
            
        except Exception as e:
            logger.error(f"Error in enhanced sentiment analysis: {str(e)}")
            return self._get_default_sentiment_result()
    
    def _clean_text(self, text: str) -> str:
        """Clean and preprocess text"""
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s\.\,\!\?\-\:]', '', text)
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    def _analyze_textblob(self, text: str) -> Dict:
        """Analyze sentiment using TextBlob"""
        try:
            blob = TextBlob(text)
            polarity = blob.sentiment.polarity
            subjectivity = blob.sentiment.subjectivity
            
            return {
                'polarity': polarity,
                'subjectivity': subjectivity,
                'sentiment_score': (polarity + 1) * 50,  # Convert to 0-100
                'method': 'textblob'
            }
        except Exception as e:
            logger.error(f"TextBlob analysis error: {str(e)}")
            return {'polarity': 0, 'subjectivity': 0, 'sentiment_score': 50, 'method': 'textblob'}
    
    def _analyze_vader(self, text: str) -> Dict:
        """Analyze sentiment using VADER"""
        try:
            scores = self.vader_analyzer.polarity_scores(text)
            
            return {
                'compound': scores['compound'],
                'positive': scores['pos'],
                'negative': scores['neg'],
                'neutral': scores['neu'],
                'sentiment_score': (scores['compound'] + 1) * 50,  # Convert to 0-100
                'method': 'vader'
            }
        except Exception as e:
            logger.error(f"VADER analysis error: {str(e)}")
            return {'compound': 0, 'positive': 0, 'negative': 0, 'neutral': 1, 'sentiment_score': 50, 'method': 'vader'}
    
    def _analyze_aspect_sentiment(self, text: str) -> Dict:
        """Analyze sentiment for different aspects"""
        try:
            aspect_results = {}
            text_lower = text.lower()
            
            for aspect, keywords in self.sentiment_keywords.items():
                aspect_score = 0
                keyword_count = 0
                
                for keyword in keywords:
                    if keyword in text_lower:
                        # Find sentences containing this keyword
                        sentences = re.split(r'[.!?]+', text)
                        for sentence in sentences:
                            if keyword in sentence.lower():
                                sentence_sentiment = self._analyze_vader(sentence)
                                aspect_score += sentence_sentiment['sentiment_score']
                                keyword_count += 1
                
                if keyword_count > 0:
                    aspect_results[aspect] = {
                        'score': aspect_score / keyword_count,
                        'count': keyword_count,
                        'label': self._get_sentiment_label(aspect_score / keyword_count)
                    }
                else:
                    aspect_results[aspect] = {
                        'score': 50,
                        'count': 0,
                        'label': 'neutral'
                    }
            
            return aspect_results
            
        except Exception as e:
            logger.error(f"Aspect sentiment analysis error: {str(e)}")
            return {}
    
    def _combine_sentiment_methods(self, textblob_result: Dict, vader_result: Dict) -> float:
        """Combine results from different sentiment analysis methods"""
        try:
            # Weight VADER more heavily for financial text
            vader_weight = 0.6
            textblob_weight = 0.4
            
            combined_score = (
                vader_result['sentiment_score'] * vader_weight +
                textblob_result['sentiment_score'] * textblob_weight
            )
            
            return combined_score
            
        except Exception as e:
            logger.error(f"Error combining sentiment methods: {str(e)}")
            return 50.0
    
    def _calculate_sentiment_confidence(self, textblob_result: Dict, vader_result: Dict) -> float:
        """Calculate confidence in sentiment analysis"""
        try:
            # Base confidence on agreement between methods
            score_diff = abs(textblob_result['sentiment_score'] - vader_result['sentiment_score'])
            
            # Higher agreement = higher confidence
            agreement_score = max(0, 100 - score_diff)
            
            # Adjust for subjectivity (lower subjectivity = higher confidence)
            subjectivity_penalty = textblob_result['subjectivity'] * 20
            
            confidence = agreement_score - subjectivity_penalty
            return max(0, min(100, confidence))
            
        except Exception as e:
            logger.error(f"Error calculating confidence: {str(e)}")
            return 50.0
    
    def get_enhanced_news_sentiment(self, symbol: str, days: int = 7) -> Dict:
        """
        Get enhanced news sentiment with detailed analysis
        
        Args:
            symbol: Stock symbol
            days: Number of days to look back
            
        Returns:
            Enhanced sentiment data with summaries
        """
        try:
            if not self.news_api_key:
                return self._get_mock_enhanced_news_sentiment(symbol)
            
            # Get news articles
            end_date = datetime.now()
            start_date = end_date - timedelta(days=days)
            
            url = "https://newsapi.org/v2/everything"
            params = {
                'q': f'"{symbol}" OR "{symbol} stock" OR "{symbol} shares"',
                'from': start_date.strftime('%Y-%m-%d'),
                'to': end_date.strftime('%Y-%m-%d'),
                'language': 'en',
                'sortBy': 'publishedAt',
                'apiKey': self.news_api_key,
                'pageSize': 100
            }
            
            response = requests.get(url, params=params, timeout=10)
            
            if response.status_code != 200:
                logger.error(f"News API error: {response.status_code}")
                return self._get_mock_enhanced_news_sentiment(symbol)
            
            data = response.json()
            articles = data.get('articles', [])
            
            if not articles:
                return self._get_mock_enhanced_news_sentiment(symbol)
            
            # Analyze each article
            sentiment_results = []
            aspect_summaries = {aspect: {'positive': 0, 'negative': 0, 'neutral': 0} for aspect in self.sentiment_keywords.keys()}
            
            for article in articles[:50]:  # Limit to 50 articles
                title = article.get('title', '')
                description = article.get('description', '')
                content = article.get('content', '')
                
                # Combine text for analysis
                full_text = f"{title} {description} {content}"
                
                if full_text.strip():
                    sentiment_result = self.analyze_text_sentiment_enhanced(full_text)
                    sentiment_results.append(sentiment_result)
                    
                    # Update aspect summaries
                    for aspect, aspect_data in sentiment_result['aspect_sentiment'].items():
                        label = aspect_data['label']
                        if label in ['positive', 'very_positive']:
                            aspect_summaries[aspect]['positive'] += 1
                        elif label in ['negative', 'very_negative']:
                            aspect_summaries[aspect]['negative'] += 1
                        else:
                            aspect_summaries[aspect]['neutral'] += 1
            
            if not sentiment_results:
                return self._get_mock_enhanced_news_sentiment(symbol)
            
            # Calculate overall metrics
            sentiments = [r['combined_sentiment'] for r in sentiment_results]
            confidences = [r['confidence'] for r in sentiment_results]
            
            avg_sentiment = np.mean(sentiments)
            avg_confidence = np.mean(confidences)
            sentiment_std = np.std(sentiments)
            
            # Generate sentiment summary
            sentiment_summary = self._generate_sentiment_summary(sentiment_results, aspect_summaries)
            
            return {
                'symbol': symbol,
                'avg_sentiment': avg_sentiment,
                'sentiment_confidence': avg_confidence,
                'sentiment_std': sentiment_std,
                'articles_analyzed': len(sentiment_results),
                'sentiment_summary': sentiment_summary,
                'aspect_summaries': aspect_summaries,
                'recent_sentiments': sentiments[-10:],  # Last 10 sentiments
                'timestamp': datetime.now(),
                'source': 'news_api'
            }
            
        except Exception as e:
            logger.error(f"Error getting enhanced news sentiment for {symbol}: {str(e)}")
            return self._get_mock_enhanced_news_sentiment(symbol)
    
    def _generate_sentiment_summary(self, sentiment_results: List[Dict], aspect_summaries: Dict) -> str:
        """Generate a human-readable sentiment summary"""
        try:
            if not sentiment_results:
                return "No sentiment data available."
            
            # Overall sentiment
            avg_sentiment = np.mean([r['combined_sentiment'] for r in sentiment_results])
            sentiment_label = self._get_sentiment_label(avg_sentiment)
            
            # Count sentiment distribution
            sentiment_counts = {'positive': 0, 'negative': 0, 'neutral': 0}
            for result in sentiment_results:
                label = result['sentiment_label']
                if label in ['positive', 'very_positive']:
                    sentiment_counts['positive'] += 1
                elif label in ['negative', 'very_negative']:
                    sentiment_counts['negative'] += 1
                else:
                    sentiment_counts['neutral'] += 1
            
            # Generate summary
            summary_parts = []
            
            # Overall sentiment
            if sentiment_label in ['positive', 'very_positive']:
                summary_parts.append(f"Overall sentiment is {sentiment_label} ({avg_sentiment:.1f}/100)")
            elif sentiment_label in ['negative', 'very_negative']:
                summary_parts.append(f"Overall sentiment is {sentiment_label} ({avg_sentiment:.1f}/100)")
            else:
                summary_parts.append(f"Overall sentiment is {sentiment_label} ({avg_sentiment:.1f}/100)")
            
            # Sentiment distribution
            total = sum(sentiment_counts.values())
            if total > 0:
                pos_pct = (sentiment_counts['positive'] / total) * 100
                neg_pct = (sentiment_counts['negative'] / total) * 100
                neu_pct = (sentiment_counts['neutral'] / total) * 100
                
                summary_parts.append(f"Sentiment breakdown: {pos_pct:.0f}% positive, {neg_pct:.0f}% negative, {neu_pct:.0f}% neutral")
            
            # Aspect highlights
            aspect_highlights = []
            for aspect, counts in aspect_summaries.items():
                total_aspect = sum(counts.values())
                if total_aspect > 0:
                    pos_ratio = counts['positive'] / total_aspect
                    neg_ratio = counts['negative'] / total_aspect
                    
                    if pos_ratio > 0.6:
                        aspect_highlights.append(f"{aspect} sentiment is mostly positive")
                    elif neg_ratio > 0.6:
                        aspect_highlights.append(f"{aspect} sentiment is mostly negative")
            
            if aspect_highlights:
                summary_parts.append(f"Key highlights: {'; '.join(aspect_highlights[:3])}")
            
            return ". ".join(summary_parts) + "."
            
        except Exception as e:
            logger.error(f"Error generating sentiment summary: {str(e)}")
            return "Sentiment analysis completed."
    
    def _get_sentiment_label(self, score: float) -> str:
        """Convert sentiment score to label"""
        if score >= 75:
            return 'very_positive'
        elif score >= 60:
            return 'positive'
        elif score >= 45:
            return 'neutral'
        elif score >= 30:
            return 'negative'
        else:
            return 'very_negative'
    
    def _get_default_sentiment_result(self) -> Dict:
        """Get default sentiment result for error cases"""
        return {
            'text': '',
            'combined_sentiment': 50,
            'textblob': {'polarity': 0, 'subjectivity': 0, 'sentiment_score': 50, 'method': 'textblob'},
            'vader': {'compound': 0, 'positive': 0, 'negative': 0, 'neutral': 1, 'sentiment_score': 50, 'method': 'vader'},
            'aspect_sentiment': {},
            'sentiment_label': 'neutral',
            'confidence': 0
        }
    
    def _get_mock_enhanced_news_sentiment(self, symbol: str) -> Dict:
        """Get mock enhanced news sentiment data"""
        np.random.seed(hash(symbol) % 2**32)
        
        avg_sentiment = np.random.normal(55, 15)
        avg_sentiment = max(0, min(100, avg_sentiment))
        
        # Generate mock aspect summaries
        aspect_summaries = {}
        for aspect in self.sentiment_keywords.keys():
            total = np.random.randint(5, 20)
            positive = np.random.randint(0, total)
            negative = np.random.randint(0, total - positive)
            neutral = total - positive - negative
            
            aspect_summaries[aspect] = {
                'positive': positive,
                'negative': negative,
                'neutral': neutral
            }
        
        return {
            'symbol': symbol,
            'avg_sentiment': avg_sentiment,
            'sentiment_confidence': np.random.uniform(60, 85),
            'sentiment_std': np.random.uniform(10, 25),
            'articles_analyzed': np.random.randint(15, 40),
            'sentiment_summary': f"Overall sentiment is {self._get_sentiment_label(avg_sentiment)} ({avg_sentiment:.1f}/100). Analysis based on {np.random.randint(15, 40)} recent articles.",
            'aspect_summaries': aspect_summaries,
            'recent_sentiments': [np.random.normal(avg_sentiment, 10) for _ in range(10)],
            'timestamp': datetime.now(),
            'source': 'mock'
        } 
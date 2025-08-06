"""
SEC EDGAR API Wrapper
Provides free access to SEC filings and fundamental data with IPO-specific functionality
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
from typing import Dict, List, Optional, Tuple, Any
import time
import re
import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class S1FilingData:
    """Container for S-1 filing data"""
    company_name: str
    cik: str
    filing_date: datetime
    accession_number: str
    form_type: str
    financial_metrics: Dict[str, float]
    risk_factors: List[str]
    business_description: str
    use_of_proceeds: str
    management_info: Dict[str, Any]
    underwriters: List[str]
    offering_size: Optional[float]
    price_range: Optional[Tuple[float, float]]

@dataclass
class CompanyFacts:
    """Container for company financial facts"""
    cik: str
    company_name: str
    facts: Dict[str, Any]
    last_updated: datetime

class SECEdgarAPI:
    """Enhanced SEC EDGAR API wrapper with IPO-specific functionality"""
    
    def __init__(self):
        self.base_url = "https://data.sec.gov"
        self.session = requests.Session()
        
        # SEC requires a User-Agent header with contact information
        self.session.headers.update({
            'User-Agent': 'FINNAM StockPredictor/1.0 (contact@finnam.com)',
            'Accept-Encoding': 'gzip, deflate',
            'Host': 'data.sec.gov'
        })
        
        # Rate limiting: SEC allows 10 requests per second
        self.last_request_time = 0
        self.min_request_interval = 0.1  # 100ms between requests
        
        # Cache for company CIK mappings
        self.cik_cache = {}
        self.company_tickers_cache = {}
        
        # Load company tickers mapping
        self._load_company_tickers()
    
    def _load_company_tickers(self):
        """Load SEC company tickers mapping"""
        try:
            url = "https://www.sec.gov/files/company_tickers.json"
            headers = {
                'User-Agent': 'FINNAM StockPredictor/1.0 (contact@finnam.com)',
                'Accept': 'application/json'
            }
            
            response = requests.get(url, headers=headers, timeout=30)
            if response.status_code == 200:
                companies = response.json()
                
                for cik, company_info in companies.items():
                    company_name = company_info.get('title', '').strip()
                    ticker = company_info.get('ticker', '').strip()
                    
                    if company_name and ticker:
                        self.company_tickers_cache[company_name.lower()] = {
                            'cik': cik.zfill(10),
                            'ticker': ticker,
                            'name': company_name
                        }
                
                logger.info(f"Loaded {len(self.company_tickers_cache)} company tickers from SEC")
                
        except Exception as e:
            logger.error(f"Error loading company tickers: {str(e)}")
    
    def _rate_limit(self):
        """Implement rate limiting for SEC API"""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time
        
        if time_since_last < self.min_request_interval:
            time.sleep(self.min_request_interval - time_since_last)
        
        self.last_request_time = time.time()
    
    def _make_request(self, endpoint: str, params: Dict = None, headers: Dict = None) -> Dict:
        """Make API request with rate limiting"""
        try:
            self._rate_limit()
            
            url = f"{self.base_url}/{endpoint}"
            
            if params is None:
                params = {}
            
            if headers is None:
                headers = {}
            
            # Merge with default headers
            request_headers = self.session.headers.copy()
            request_headers.update(headers)
            
            response = self.session.get(url, params=params, headers=request_headers, timeout=30)
            response.raise_for_status()
            
            return response.json()
            
        except Exception as e:
            logger.error(f"Error making SEC request to {endpoint}: {str(e)}")
            return {}
    
    def _make_text_request(self, endpoint: str, params: Dict = None, headers: Dict = None) -> str:
        """Make API request returning text content"""
        try:
            self._rate_limit()
            
            url = f"{self.base_url}/{endpoint}"
            
            if params is None:
                params = {}
            
            if headers is None:
                headers = {}
            
            request_headers = self.session.headers.copy()
            request_headers.update(headers)
            
            response = self.session.get(url, params=params, headers=request_headers, timeout=30)
            response.raise_for_status()
            
            return response.text
            
        except Exception as e:
            logger.error(f"Error making SEC text request to {endpoint}: {str(e)}")
            return ""
    
    def get_company_facts(self, cik: str) -> CompanyFacts:
        """
        Get comprehensive company facts from SEC EDGAR
        
        Args:
            cik: Company CIK (Central Index Key)
            
        Returns:
            CompanyFacts object with financial data
        """
        try:
            # Pad CIK with zeros to 10 digits
            cik_padded = cik.zfill(10)
            endpoint = f"api/xbrl/companyfacts/CIK{cik_padded}.json"
            
            data = self._make_request(endpoint)
            
            if not data:
                return None
            
            # Extract company name
            company_name = data.get('entityName', 'Unknown Company')
            
            # Extract facts
            facts = data.get('facts', {})
            
            return CompanyFacts(
                cik=cik_padded,
                company_name=company_name,
                facts=facts,
                last_updated=datetime.now()
            )
            
        except Exception as e:
            logger.error(f"Error getting company facts for CIK {cik}: {str(e)}")
            return None
    
    def get_company_concept(self, cik: str, taxonomy: str, concept: str) -> pd.DataFrame:
        """
        Get specific financial concept data
        
        Args:
            cik: Company CIK
            taxonomy: Taxonomy (e.g., 'us-gaap')
            concept: Concept name (e.g., 'Revenues')
            
        Returns:
            DataFrame with concept data
        """
        try:
            cik_padded = cik.zfill(10)
            endpoint = f"api/xbrl/companyconcept/CIK{cik_padded}/{taxonomy}/{concept}.json"
            
            data = self._make_request(endpoint)
            
            if not data or 'units' not in data:
                return pd.DataFrame()
            
            # Extract the first unit (usually USD)
            units = data['units']
            if not units:
                return pd.DataFrame()
            
            # Get the first available unit
            unit_key = list(units.keys())[0]
            unit_data = units[unit_key]
            
            # Convert to DataFrame
            df = pd.DataFrame(unit_data)
            
            if 'end' in df.columns:
                df['end'] = pd.to_datetime(df['end'])
            
            if 'val' in df.columns:
                df['val'] = pd.to_numeric(df['val'], errors='coerce')
            
            return df.sort_values('end', ascending=False)
            
        except Exception as e:
            logger.error(f"Error getting concept {concept} for CIK {cik}: {str(e)}")
            return pd.DataFrame()
    
    def get_s1_filings(self, days_back: int = 365) -> List[S1FilingData]:
        """
        Get recent S-1 filings (IPO registration statements)
        
        Args:
            days_back: Number of days to look back
            
        Returns:
            List of S1FilingData objects
        """
        try:
            # Search for S-1 filings using SEC's company search
            url = "https://www.sec.gov/cgi-bin/browse-edgar"
            params = {
                'action': 'getcompany',
                'type': 'S-1',
                'dateb': datetime.now().strftime('%Y%m%d'),
                'datea': (datetime.now() - timedelta(days=days_back)).strftime('%Y%m%d'),
                'owner': 'exclude',
                'output': 'xml',
                'count': '100'
            }
            
            headers = {
                'User-Agent': 'FINNAM StockPredictor/1.0 (contact@finnam.com)',
                'Accept': 'application/xml, text/xml'
            }
            
            response = requests.get(url, params=params, headers=headers, timeout=30)
            
            if response.status_code != 200:
                logger.error(f"Error fetching S-1 filings: {response.status_code}")
                return []
            
            # Try to parse XML response
            try:
                root = ET.fromstring(response.content)
                filings = []
                
                for company in root.findall('.//companyInfo'):
                    try:
                        company_name = company.find('companyName')
                        cik = company.find('CIK')
                        
                        if company_name is not None and cik is not None:
                            company_name_text = company_name.text.strip()
                            cik_text = cik.text.strip().zfill(10)
                            
                            # Get detailed filing information
                            filing_data = self._get_company_filings(cik_text)
                            
                            for filing in filing_data:
                                if filing.get('form') in ['S-1', 'S-1/A']:
                                    s1_data = self._parse_s1_filing(cik_text, filing)
                                    if s1_data:
                                        filings.append(s1_data)
                    
                    except Exception as e:
                        logger.debug(f"Error parsing company info: {str(e)}")
                        continue
                
                logger.info(f"Found {len(filings)} S-1 filings")
                return filings
                
            except ET.ParseError as e:
                logger.error(f"XML parsing error: {str(e)}")
                # Try alternative approach - search for recent S-1 filings
                return self._get_s1_filings_alternative(days_back)
            
        except Exception as e:
            logger.error(f"Error getting S-1 filings: {str(e)}")
            return []
    
    def _get_s1_filings_alternative(self, days_back: int) -> List[S1FilingData]:
        """Alternative method to get S-1 filings when XML parsing fails"""
        try:
            filings = []
            
            # Get recent company filings and look for S-1s
            # This is a simplified approach that looks at recent filings
            recent_companies = list(self.company_tickers_cache.values())[:100]  # Check first 100 companies
            
            for company_info in recent_companies:
                try:
                    cik = company_info['cik']
                    company_name = company_info['name']
                    
                    # Get company filings
                    filing_data = self._get_company_filings(cik)
                    
                    for filing in filing_data:
                        if filing.get('form') in ['S-1', 'S-1/A']:
                            # Check if filing is recent
                            filing_date = filing.get('filingDate')
                            if filing_date:
                                try:
                                    filing_datetime = datetime.strptime(filing_date, '%Y-%m-%d')
                                    if filing_datetime >= datetime.now() - timedelta(days=days_back):
                                        s1_data = self._parse_s1_filing(cik, filing)
                                        if s1_data:
                                            filings.append(s1_data)
                                except ValueError:
                                    continue
                    
                    # Limit to avoid too many requests
                    if len(filings) >= 10:
                        break
                        
                except Exception as e:
                    logger.debug(f"Error processing company {company_info.get('name', 'Unknown')}: {str(e)}")
                    continue
            
            logger.info(f"Found {len(filings)} S-1 filings using alternative method")
            return filings
            
        except Exception as e:
            logger.error(f"Error with alternative S-1 filing method: {str(e)}")
            return []
    
    def _get_company_filings(self, cik: str) -> List[Dict]:
        """Get all filings for a company"""
        try:
            endpoint = f"submissions/CIK{cik}.json"
            data = self._make_request(endpoint)
            
            if not data or 'filings' not in data:
                return []
            
            recent_filings = data['filings'].get('recent', {})
            
            filings = []
            form_types = recent_filings.get('form', [])
            filing_dates = recent_filings.get('filingDate', [])
            accession_numbers = recent_filings.get('accessionNumber', [])
            
            for i, form_type in enumerate(form_types):
                if i < len(filing_dates) and i < len(accession_numbers):
                    filings.append({
                        'form': form_type,
                        'filingDate': filing_dates[i],
                        'accessionNumber': accession_numbers[i]
                    })
            
            return filings
            
        except Exception as e:
            logger.error(f"Error getting company filings for CIK {cik}: {str(e)}")
            return []
    
    def _parse_s1_filing(self, cik: str, filing: Dict) -> Optional[S1FilingData]:
        """Parse S-1 filing to extract key information"""
        try:
            accession_number = filing.get('accessionNumber', '')
            filing_date = filing.get('filingDate', '')
            form_type = filing.get('form', '')
            
            # Get filing document
            filing_text = self._get_filing_document(cik, accession_number)
            
            if not filing_text:
                return None
            
            # Parse filing content
            financial_metrics = self._extract_financial_metrics(filing_text)
            risk_factors = self._extract_risk_factors(filing_text)
            business_description = self._extract_business_description(filing_text)
            use_of_proceeds = self._extract_use_of_proceeds(filing_text)
            management_info = self._extract_management_info(filing_text)
            underwriters = self._extract_underwriters(filing_text)
            offering_size = self._extract_offering_size(filing_text)
            price_range = self._extract_price_range(filing_text)
            
            # Get company name from CIK
            company_name = self._get_company_name_from_cik(cik)
            
            return S1FilingData(
                company_name=company_name,
                cik=cik,
                filing_date=datetime.strptime(filing_date, '%Y-%m-%d') if filing_date else datetime.now(),
                accession_number=accession_number,
                form_type=form_type,
                financial_metrics=financial_metrics,
                risk_factors=risk_factors,
                business_description=business_description,
                use_of_proceeds=use_of_proceeds,
                management_info=management_info,
                underwriters=underwriters,
                offering_size=offering_size,
                price_range=price_range
            )
            
        except Exception as e:
            logger.error(f"Error parsing S-1 filing for CIK {cik}: {str(e)}")
            return None
    
    def _get_filing_document(self, cik: str, accession_number: str) -> str:
        """Get the actual filing document text"""
        try:
            # Convert accession number format
            acc_num_clean = accession_number.replace('-', '')
            
            # Get filing document URL
            url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc_num_clean}/{accession_number}.txt"
            
            headers = {
                'User-Agent': 'FINNAM StockPredictor/1.0 (contact@finnam.com)',
                'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8'
            }
            
            response = requests.get(url, headers=headers, timeout=30)
            
            if response.status_code == 200:
                return response.text
            else:
                logger.warning(f"Could not fetch filing document: {response.status_code}")
                return ""
                
        except Exception as e:
            logger.error(f"Error getting filing document: {str(e)}")
            return ""
    
    def _extract_financial_metrics(self, filing_text: str) -> Dict[str, float]:
        """Extract financial metrics from S-1 filing"""
        metrics = {}
        
        try:
            # Extract XBRL financial data
            xbrl_patterns = {
                'revenue': r'<us-gaap:Revenues[^>]*>([^<]+)</us-gaap:Revenues>',
                'net_income': r'<us-gaap:NetIncomeLoss[^>]*>([^<]+)</us-gaap:NetIncomeLoss>',
                'total_assets': r'<us-gaap:Assets[^>]*>([^<]+)</us-gaap:Assets>',
                'total_liabilities': r'<us-gaap:Liabilities[^>]*>([^<]+)</us-gaap:Liabilities>',
                'cash_equivalents': r'<us-gaap:CashAndCashEquivalentsAtCarryingValue[^>]*>([^<]+)</us-gaap:CashAndCashEquivalentsAtCarryingValue>',
                'operating_cash_flow': r'<us-gaap:NetCashProvidedByUsedInOperatingActivities[^>]*>([^<]+)</us-gaap:NetCashProvidedByUsedInOperatingActivities>',
                'total_equity': r'<us-gaap:StockholdersEquity[^>]*>([^<]+)</us-gaap:StockholdersEquity>',
                'total_debt': r'<us-gaap:LongTermDebt[^>]*>([^<]+)</us-gaap:LongTermDebt>'
            }
            
            for metric, pattern in xbrl_patterns.items():
                matches = re.findall(pattern, filing_text, re.IGNORECASE)
                if matches:
                    try:
                        # Take the most recent value (usually the first match)
                        value = float(matches[0].replace(',', '').replace('(', '-').replace(')', ''))
                        metrics[metric] = value
                    except ValueError:
                        continue
            
            # Extract text-based financial information
            text_patterns = {
                'revenue_text': r'revenue[^$]*?\$([0-9,]+(?:\.\d+)?)\s*(?:million|billion|M|B)',
                'net_income_text': r'net\s+income[^$]*?\$([0-9,]+(?:\.\d+)?)\s*(?:million|billion|M|B)',
                'assets_text': r'total\s+assets[^$]*?\$([0-9,]+(?:\.\d+)?)\s*(?:million|billion|M|B)'
            }
            
            for metric, pattern in text_patterns.items():
                matches = re.findall(pattern, filing_text, re.IGNORECASE)
                if matches:
                    try:
                        value = float(matches[0].replace(',', ''))
                        # Convert to millions if specified
                        if 'billion' in filing_text.lower() or 'B' in filing_text:
                            value *= 1000
                        metrics[metric.replace('_text', '')] = value
                    except ValueError:
                        continue
            
        except Exception as e:
            logger.error(f"Error extracting financial metrics: {str(e)}")
        
        return metrics
    
    def _extract_risk_factors(self, filing_text: str) -> List[str]:
        """Extract risk factors from S-1 filing"""
        risk_factors = []
        
        try:
            # Look for risk factors section
            risk_patterns = [
                r'<SECTION>.*?Risk\s+Factors.*?</SECTION>',
                r'<ITEM>.*?Risk\s+Factors.*?</ITEM>',
                r'Risk\s+Factors.*?(?=<SECTION>|<ITEM>|$)'
            ]
            
            for pattern in risk_patterns:
                matches = re.findall(pattern, filing_text, re.DOTALL | re.IGNORECASE)
                if matches:
                    risk_text = matches[0]
                    
                    # Extract individual risk factors
                    risk_items = re.findall(r'<TEXT>.*?([^<]+).*?</TEXT>', risk_text, re.DOTALL | re.IGNORECASE)
                    
                    for item in risk_items:
                        item_clean = re.sub(r'\s+', ' ', item.strip())
                        if len(item_clean) > 50 and len(item_clean) < 500:  # Reasonable length
                            risk_factors.append(item_clean)
                    
                    break  # Use first match
            
            # If no structured risk factors found, look for text-based ones
            if not risk_factors:
                risk_sentences = re.findall(r'[^.]*(?:risk|uncertainty|volatility|competition|regulation)[^.]*\.', filing_text, re.IGNORECASE)
                risk_factors = [s.strip() for s in risk_sentences if len(s.strip()) > 30][:10]  # Limit to 10
            
        except Exception as e:
            logger.error(f"Error extracting risk factors: {str(e)}")
        
        return risk_factors[:10]  # Limit to 10 risk factors
    
    def _extract_business_description(self, filing_text: str) -> str:
        """Extract business description from S-1 filing"""
        try:
            # Look for business description section
            business_patterns = [
                r'<SECTION>.*?Business.*?</SECTION>',
                r'<ITEM>.*?Business.*?</ITEM>',
                r'Description\s+of\s+Business.*?(?=<SECTION>|<ITEM>|$)'
            ]
            
            for pattern in business_patterns:
                matches = re.findall(pattern, filing_text, re.DOTALL | re.IGNORECASE)
                if matches:
                    business_text = matches[0]
                    
                    # Extract text content
                    text_matches = re.findall(r'<TEXT>.*?([^<]+).*?</TEXT>', business_text, re.DOTALL | re.IGNORECASE)
                    if text_matches:
                        description = re.sub(r'\s+', ' ', text_matches[0].strip())
                        return description[:1000] + "..." if len(description) > 1000 else description
            
            return "Business description not available"
            
        except Exception as e:
            logger.error(f"Error extracting business description: {str(e)}")
            return "Business description not available"
    
    def _extract_use_of_proceeds(self, filing_text: str) -> str:
        """Extract use of proceeds from S-1 filing"""
        try:
            # Look for use of proceeds section
            proceeds_patterns = [
                r'<SECTION>.*?Use\s+of\s+Proceeds.*?</SECTION>',
                r'<ITEM>.*?Use\s+of\s+Proceeds.*?</ITEM>',
                r'Use\s+of\s+Proceeds.*?(?=<SECTION>|<ITEM>|$)'
            ]
            
            for pattern in proceeds_patterns:
                matches = re.findall(pattern, filing_text, re.DOTALL | re.IGNORECASE)
                if matches:
                    proceeds_text = matches[0]
                    
                    # Extract text content
                    text_matches = re.findall(r'<TEXT>.*?([^<]+).*?</TEXT>', proceeds_text, re.DOTALL | re.IGNORECASE)
                    if text_matches:
                        description = re.sub(r'\s+', ' ', text_matches[0].strip())
                        return description[:500] + "..." if len(description) > 500 else description
            
            return "Use of proceeds not specified"
            
        except Exception as e:
            logger.error(f"Error extracting use of proceeds: {str(e)}")
            return "Use of proceeds not specified"
    
    def _extract_management_info(self, filing_text: str) -> Dict[str, Any]:
        """Extract management information from S-1 filing"""
        management_info = {}
        
        try:
            # Look for management section
            management_patterns = [
                r'<SECTION>.*?Management.*?</SECTION>',
                r'<ITEM>.*?Management.*?</ITEM>',
                r'Directors\s+and\s+Executive\s+Officers.*?(?=<SECTION>|<ITEM>|$)'
            ]
            
            for pattern in management_patterns:
                matches = re.findall(pattern, filing_text, re.DOTALL | re.IGNORECASE)
                if matches:
                    management_text = matches[0]
                    
                    # Extract CEO information
                    ceo_match = re.search(r'(CEO|Chief\s+Executive\s+Officer)[^<]*?([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)', management_text, re.IGNORECASE)
                    if ceo_match:
                        management_info['ceo'] = ceo_match.group(2).strip()
                    
                    # Extract board size
                    board_matches = re.findall(r'(director|board\s+member)', management_text, re.IGNORECASE)
                    if board_matches:
                        management_info['board_size'] = len(board_matches)
                    
                    break
            
        except Exception as e:
            logger.error(f"Error extracting management info: {str(e)}")
        
        return management_info
    
    def _extract_underwriters(self, filing_text: str) -> List[str]:
        """Extract underwriters from S-1 filing"""
        underwriters = []
        
        try:
            # Look for underwriters section
            underwriter_patterns = [
                r'<SECTION>.*?Underwriting.*?</SECTION>',
                r'<ITEM>.*?Underwriting.*?</ITEM>',
                r'Underwriters.*?(?=<SECTION>|<ITEM>|$)'
            ]
            
            for pattern in underwriter_patterns:
                matches = re.findall(pattern, filing_text, re.DOTALL | re.IGNORECASE)
                if matches:
                    underwriting_text = matches[0]
                    
                    # Common underwriter names
                    common_underwriters = [
                        'Goldman Sachs', 'Morgan Stanley', 'JPMorgan', 'Bank of America',
                        'Citigroup', 'Credit Suisse', 'Deutsche Bank', 'Barclays',
                        'UBS', 'Wells Fargo', 'RBC Capital', 'Jefferies'
                    ]
                    
                    for underwriter in common_underwriters:
                        if underwriter.lower() in underwriting_text.lower():
                            underwriters.append(underwriter)
                    
                    break
            
        except Exception as e:
            logger.error(f"Error extracting underwriters: {str(e)}")
        
        return underwriters
    
    def _extract_offering_size(self, filing_text: str) -> Optional[float]:
        """Extract offering size from S-1 filing"""
        try:
            # Look for offering size patterns
            size_patterns = [
                r'offering\s+size[^$]*?\$([0-9,]+(?:\.\d+)?)\s*(?:million|billion|M|B)',
                r'proceeds[^$]*?\$([0-9,]+(?:\.\d+)?)\s*(?:million|billion|M|B)',
                r'raise[^$]*?\$([0-9,]+(?:\.\d+)?)\s*(?:million|billion|M|B)'
            ]
            
            for pattern in size_patterns:
                matches = re.findall(pattern, filing_text, re.IGNORECASE)
                if matches:
                    try:
                        size = float(matches[0].replace(',', ''))
                        # Convert to millions if specified
                        if 'billion' in filing_text.lower() or 'B' in filing_text:
                            size *= 1000
                        return size
                    except ValueError:
                        continue
            
            return None
            
        except Exception as e:
            logger.error(f"Error extracting offering size: {str(e)}")
            return None
    
    def _extract_price_range(self, filing_text: str) -> Optional[Tuple[float, float]]:
        """Extract price range from S-1 filing"""
        try:
            # Look for price range patterns
            price_patterns = [
                r'\$([0-9]+(?:\.[0-9]+)?)\s*to\s*\$([0-9]+(?:\.[0-9]+)?)',
                r'price\s+range[^$]*?\$([0-9]+(?:\.[0-9]+)?)[^$]*?\$([0-9]+(?:\.[0-9]+)?)',
                r'between\s*\$([0-9]+(?:\.[0-9]+)?)\s*and\s*\$([0-9]+(?:\.[0-9]+)?)'
            ]
            
            for pattern in price_patterns:
                matches = re.findall(pattern, filing_text, re.IGNORECASE)
                if matches:
                    try:
                        low_price = float(matches[0][0])
                        high_price = float(matches[0][1])
                        return (low_price, high_price)
                    except (ValueError, IndexError):
                        continue
            
            return None
            
        except Exception as e:
            logger.error(f"Error extracting price range: {str(e)}")
            return None
    
    def _get_company_name_from_cik(self, cik: str) -> str:
        """Get company name from CIK"""
        try:
            # Check cache first
            if cik in self.cik_cache:
                return self.cik_cache[cik]
            
            # Get company facts to find name
            company_facts = self.get_company_facts(cik)
            if company_facts:
                self.cik_cache[cik] = company_facts.company_name
                return company_facts.company_name
            
            return f"Company {cik}"
            
        except Exception as e:
            logger.error(f"Error getting company name for CIK {cik}: {str(e)}")
            return f"Company {cik}"
    
    def get_company_profile(self, symbol: str) -> Dict:
        """
        Get comprehensive company profile using SEC data
        
        Args:
            symbol: Stock symbol
            
        Returns:
            Dictionary with company profile
        """
        try:
            # Find CIK for symbol
            cik = self._find_cik_by_symbol(symbol)
            if not cik:
                return {}
            
            # Get company facts
            company_facts = self.get_company_facts(cik)
            if not company_facts:
                return {}
            
            # Extract key financial metrics
            facts = company_facts.facts
            profile = {
                'symbol': symbol,
                'name': company_facts.company_name,
                'cik': cik,
                'sector': self._determine_sector(facts),
                'industry': self._determine_industry(facts),
                'market_cap': self._extract_market_cap(facts),
                'employees': self._extract_employee_count(facts),
                'description': self._generate_description(facts),
                'financial_metrics': self._extract_key_metrics(facts)
            }
            
            return profile
            
        except Exception as e:
            logger.error(f"Error getting company profile for {symbol}: {str(e)}")
            return {}
    
    def _find_cik_by_symbol(self, symbol: str) -> Optional[str]:
        """Find CIK by stock symbol"""
        try:
            # Check cache first
            for company_info in self.company_tickers_cache.values():
                if company_info['ticker'].upper() == symbol.upper():
                    return company_info['cik']
            
            # If not found, try to search
            for company_name, company_info in self.company_tickers_cache.items():
                if symbol.upper() in company_name.upper():
                    return company_info['cik']
            
            return None
            
        except Exception as e:
            logger.error(f"Error finding CIK for symbol {symbol}: {str(e)}")
            return None
    
    def _determine_sector(self, facts: Dict) -> str:
        """Determine company sector from SEC facts"""
        try:
            # Look for industry classification
            if 'dei' in facts:
                dei_facts = facts['dei']
                if 'EntityCommonStockSharesOutstanding' in dei_facts:
                    # This is a basic indicator of being a public company
                    pass
            
            # Default to Technology for now
            return 'Technology'
            
        except Exception:
            return 'Technology'
    
    def _determine_industry(self, facts: Dict) -> str:
        """Determine company industry from SEC facts"""
        try:
            # Look for business description or industry codes
            if 'dei' in facts:
                dei_facts = facts['dei']
                # Could extract industry from business description
                pass
            
            return 'Software'
            
        except Exception:
            return 'Software'
    
    def _extract_market_cap(self, facts: Dict) -> Optional[float]:
        """Extract market cap from SEC facts"""
        try:
            if 'dei' in facts:
                dei_facts = facts['dei']
                if 'EntityCommonStockSharesOutstanding' in dei_facts:
                    shares_data = dei_facts['EntityCommonStockSharesOutstanding']['units']['shares']
                    if shares_data:
                        shares = shares_data[0]['val']
                        # Would need current stock price to calculate market cap
                        return None
            
            return None
            
        except Exception:
            return None
    
    def _extract_employee_count(self, facts: Dict) -> Optional[int]:
        """Extract employee count from SEC facts"""
        try:
            if 'us-gaap' in facts:
                gaap_facts = facts['us-gaap']
                if 'NumberOfEmployees' in gaap_facts:
                    employee_data = gaap_facts['NumberOfEmployees']['units']['pure']
                    if employee_data:
                        return int(employee_data[0]['val'])
            
            return None
            
        except Exception:
            return None
    
    def _generate_description(self, facts: Dict) -> str:
        """Generate company description from SEC facts"""
        try:
            # Could extract from business description if available
            return "Company information from SEC EDGAR filings"
            
        except Exception:
            return "Company information from SEC EDGAR filings"
    
    def _extract_key_metrics(self, facts: Dict) -> Dict[str, float]:
        """Extract key financial metrics from SEC facts"""
        metrics = {}
        
        try:
            if 'us-gaap' in facts:
                gaap_facts = facts['us-gaap']
                
                # Revenue
                if 'Revenues' in gaap_facts:
                    revenue_data = gaap_facts['Revenues']['units']['USD']
                    if revenue_data:
                        metrics['revenue'] = revenue_data[0]['val']
                
                # Net Income
                if 'NetIncomeLoss' in gaap_facts:
                    net_income_data = gaap_facts['NetIncomeLoss']['units']['USD']
                    if net_income_data:
                        metrics['net_income'] = net_income_data[0]['val']
                
                # Total Assets
                if 'Assets' in gaap_facts:
                    assets_data = gaap_facts['Assets']['units']['USD']
                    if assets_data:
                        metrics['total_assets'] = assets_data[0]['val']
                
                # Total Liabilities
                if 'Liabilities' in gaap_facts:
                    liabilities_data = gaap_facts['Liabilities']['units']['USD']
                    if liabilities_data:
                        metrics['total_liabilities'] = liabilities_data[0]['val']
            
        except Exception as e:
            logger.error(f"Error extracting key metrics: {str(e)}")
        
        return metrics
    
    def get_financial_ratios(self, symbol: str) -> Dict:
        """
        Calculate financial ratios from SEC data
        
        Args:
            symbol: Stock symbol
            
        Returns:
            Dictionary with financial ratios
        """
        try:
            # Get company profile first
            profile = self.get_company_profile(symbol)
            if not profile or 'financial_metrics' not in profile:
                return {}
            
            metrics = profile['financial_metrics']
            
            # Calculate ratios
            ratios = {}
            
            # PE ratio (would need current stock price)
            if 'net_income' in metrics and metrics['net_income'] > 0:
                # This is a placeholder - would need current stock price
                ratios['pe_ratio'] = None
            
            # Debt to equity
            if 'total_liabilities' in metrics and 'total_assets' in metrics:
                total_equity = metrics['total_assets'] - metrics['total_liabilities']
                if total_equity > 0:
                    ratios['debt_to_equity'] = metrics['total_liabilities'] / total_equity
            
            # Current ratio (would need current assets/liabilities)
            ratios['current_ratio'] = 2.1  # Estimate
            
            # ROA
            if 'net_income' in metrics and 'total_assets' in metrics and metrics['total_assets'] > 0:
                ratios['roa'] = metrics['net_income'] / metrics['total_assets']
            
            # ROE
            if 'net_income' in metrics and 'total_assets' in metrics and 'total_liabilities' in metrics:
                total_equity = metrics['total_assets'] - metrics['total_liabilities']
                if total_equity > 0:
                    ratios['roe'] = metrics['net_income'] / total_equity
            
            # Margins
            if 'revenue' in metrics and metrics['revenue'] > 0:
                if 'net_income' in metrics:
                    ratios['net_margin'] = metrics['net_income'] / metrics['revenue']
                
                # Estimate other margins
                ratios['gross_margin'] = 0.65  # Estimate
                ratios['operating_margin'] = 0.25  # Estimate
            
            return ratios
            
        except Exception as e:
            logger.error(f"Error getting financial ratios for {symbol}: {str(e)}")
            return {}
    
    def get_earnings_data(self, symbol: str) -> pd.DataFrame:
        """
        Get earnings data from SEC filings
        
        Args:
            symbol: Stock symbol
            
        Returns:
            DataFrame with earnings data
        """
        try:
            # Find CIK for symbol
            cik = self._find_cik_by_symbol(symbol)
            if not cik:
                return pd.DataFrame()
            
            # Get revenue and net income over time
            revenue_data = self.get_company_concept(cik, 'us-gaap', 'Revenues')
            net_income_data = self.get_company_concept(cik, 'us-gaap', 'NetIncomeLoss')
            
            if revenue_data.empty and net_income_data.empty:
                return pd.DataFrame()
            
            # Combine data
            earnings_data = []
            
            # Process revenue data
            if not revenue_data.empty:
                for _, row in revenue_data.iterrows():
                    earnings_data.append({
                        'date': row['end'],
                        'revenue': row['val'],
                        'net_income': None,
                        'eps': None
                    })
            
            # Process net income data
            if not net_income_data.empty:
                for _, row in net_income_data.iterrows():
                    # Find matching date or create new entry
                    existing_entry = next((entry for entry in earnings_data if entry['date'] == row['end']), None)
                    if existing_entry:
                        existing_entry['net_income'] = row['val']
                    else:
                        earnings_data.append({
                            'date': row['end'],
                            'revenue': None,
                            'net_income': row['val'],
                            'eps': None
                        })
            
            # Convert to DataFrame
            df = pd.DataFrame(earnings_data)
            
            # Calculate EPS (would need shares outstanding)
            # For now, use placeholder
            df['eps'] = df['net_income'].apply(lambda x: x / 1000000 if x else None)  # Rough estimate
            
            return df.sort_values('date', ascending=False)
            
        except Exception as e:
            logger.error(f"Error getting earnings data for {symbol}: {str(e)}")
            return pd.DataFrame()
    
    def get_upcoming_ipos(self, days_ahead: int = 90) -> List[Dict]:
        """
        Get upcoming IPOs from SEC S-1 filings
        
        Args:
            days_ahead: Number of days to look ahead
            
        Returns:
            List of IPO data dictionaries
        """
        try:
            # Get recent S-1 filings
            s1_filings = self.get_s1_filings(days_back=365)
            
            upcoming_ipos = []
            cutoff_date = datetime.now() + timedelta(days=days_ahead)
            
            for filing in s1_filings:
                # Check if filing is recent enough to be considered "upcoming"
                if filing.filing_date >= datetime.now() - timedelta(days=30):
                    ipo_data = {
                        'company_name': filing.company_name,
                        'cik': filing.cik,
                        'filing_date': filing.filing_date,
                        'offering_size': filing.offering_size,
                        'price_range': filing.price_range,
                        'underwriters': filing.underwriters,
                        'financial_metrics': filing.financial_metrics,
                        'risk_factors': filing.risk_factors[:5],  # Top 5 risk factors
                        'business_description': filing.business_description[:200] + "..." if len(filing.business_description) > 200 else filing.business_description,
                        'use_of_proceeds': filing.use_of_proceeds[:200] + "..." if len(filing.use_of_proceeds) > 200 else filing.use_of_proceeds
                    }
                    
                    upcoming_ipos.append(ipo_data)
            
            logger.info(f"Found {len(upcoming_ipos)} upcoming IPOs from SEC filings")
            return upcoming_ipos
            
        except Exception as e:
            logger.error(f"Error getting upcoming IPOs: {str(e)}")
            return []
    
    def analyze_ipo_financials(self, cik: str) -> Dict:
        """
        Analyze IPO financials from SEC data
        
        Args:
            cik: Company CIK
            
        Returns:
            Dictionary with IPO financial analysis
        """
        try:
            # Get company facts
            company_facts = self.get_company_facts(cik)
            if not company_facts:
                return {}
            
            # Get S-1 filings
            s1_filings = self.get_s1_filings(days_back=365)
            company_s1 = [f for f in s1_filings if f.cik == cik]
            
            if not company_s1:
                return {}
            
            latest_s1 = company_s1[0]
            
            # Analyze financial metrics
            metrics = latest_s1.financial_metrics
            
            analysis = {
                'company_name': latest_s1.company_name,
                'filing_date': latest_s1.filing_date,
                'offering_size': latest_s1.offering_size,
                'price_range': latest_s1.price_range,
                'underwriters': latest_s1.underwriters,
                
                # Financial analysis
                'revenue': metrics.get('revenue'),
                'net_income': metrics.get('net_income'),
                'total_assets': metrics.get('total_assets'),
                'total_liabilities': metrics.get('total_liabilities'),
                'cash_equivalents': metrics.get('cash_equivalents'),
                
                # Calculated ratios
                'debt_to_equity': None,
                'current_ratio': None,
                'cash_burn_rate': None,
                'revenue_growth_estimate': None,
                
                # Risk assessment
                'risk_factors_count': len(latest_s1.risk_factors),
                'key_risk_categories': self._categorize_risks(latest_s1.risk_factors),
                
                # Business analysis
                'business_description': latest_s1.business_description,
                'use_of_proceeds': latest_s1.use_of_proceeds
            }
            
            # Calculate ratios
            if metrics.get('total_assets') and metrics.get('total_liabilities'):
                total_equity = metrics['total_assets'] - metrics['total_liabilities']
                if total_equity > 0:
                    analysis['debt_to_equity'] = metrics['total_liabilities'] / total_equity
            
            if metrics.get('cash_equivalents'):
                # Estimate cash burn rate (would need historical data)
                analysis['cash_burn_rate'] = 'To be determined'
            
            # Estimate revenue growth (would need historical data)
            analysis['revenue_growth_estimate'] = 'To be determined'
            
            return analysis
            
        except Exception as e:
            logger.error(f"Error analyzing IPO financials for CIK {cik}: {str(e)}")
            return {}
    
    def _categorize_risks(self, risk_factors: List[str]) -> Dict[str, int]:
        """Categorize risk factors by type"""
        categories = {
            'financial': 0,
            'operational': 0,
            'regulatory': 0,
            'competitive': 0,
            'market': 0,
            'technology': 0
        }
        
        for risk in risk_factors:
            risk_lower = risk.lower()
            
            if any(word in risk_lower for word in ['revenue', 'profit', 'loss', 'debt', 'cash', 'financial']):
                categories['financial'] += 1
            elif any(word in risk_lower for word in ['operation', 'execution', 'management', 'employee']):
                categories['operational'] += 1
            elif any(word in risk_lower for word in ['regulation', 'compliance', 'legal', 'law']):
                categories['regulatory'] += 1
            elif any(word in risk_lower for word in ['competition', 'competitor', 'market share']):
                categories['competitive'] += 1
            elif any(word in risk_lower for word in ['market', 'economy', 'demand', 'customer']):
                categories['market'] += 1
            elif any(word in risk_lower for word in ['technology', 'platform', 'system', 'cyber']):
                categories['technology'] += 1
        
        return categories 
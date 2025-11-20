"""
Data Layer: Fetch stock prices and compute statistical measures
"""
import yfinance as yf
import pandas as pd
import numpy as np
from typing import List, Tuple


def fetch_stock_data(tickers: List[str], start_date: str, end_date: str) -> pd.DataFrame:
    """
    Fetch historical stock prices using yfinance API
    
    Args:
        tickers: List of stock ticker symbols
        start_date: Start date in 'YYYY-MM-DD' format
        end_date: End date in 'YYYY-MM-DD' format
    
    Returns:
        DataFrame with stock prices (columns = tickers)
    """
    try:
        # Download data for all tickers
        data = yf.download(tickers, start=start_date, end=end_date, progress=False)
        
        # Handle MultiIndex columns (if multiple tickers)
        if isinstance(data.columns, pd.MultiIndex):
            # Extract 'Close' prices
            prices = data['Close']
        else:
            # Single ticker case
            prices = data if isinstance(data, pd.Series) else data['Close']
            prices = pd.DataFrame(prices)
            prices.columns = tickers
        
        # Forward fill missing values
        prices = prices.ffill().bfill()
        
        return prices
    
    except Exception as e:
        raise Exception(f"Error fetching data: {str(e)}")


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Compute daily returns from prices
    
    Args:
        prices: DataFrame with stock prices
    
    Returns:
        DataFrame with daily returns
    """
    returns = prices.pct_change().dropna()
    return returns


def compute_statistics(returns: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Compute expected returns, covariance matrix, and correlation matrix
    
    Args:
        returns: DataFrame with daily returns
    
    Returns:
        Tuple of (expected_returns, covariance_matrix, correlation_matrix)
        - expected_returns: Annualized expected returns (252 trading days)
        - covariance_matrix: Annualized covariance matrix
        - correlation_matrix: Correlation matrix
    """
    # Annualized expected returns (mean daily return * 252)
    expected_returns = returns.mean().values * 252
    
    # Annualized covariance matrix (daily covariance * 252)
    covariance_matrix = returns.cov().values * 252
    
    # Correlation matrix
    correlation_matrix = returns.corr()
    
    return expected_returns, covariance_matrix, correlation_matrix


def get_stock_info(tickers: List[str]) -> pd.DataFrame:
    """
    Get basic information about stocks (name, sector, etc.)
    
    Args:
        tickers: List of stock ticker symbols
    
    Returns:
        DataFrame with stock information
    """
    info_list = []
    for ticker in tickers:
        try:
            stock = yf.Ticker(ticker)
            info = stock.info
            info_list.append({
                'Ticker': ticker,
                'Name': info.get('longName', ticker),
                'Sector': info.get('sector', 'N/A'),
                'Industry': info.get('industry', 'N/A')
            })
        except:
            info_list.append({
                'Ticker': ticker,
                'Name': ticker,
                'Sector': 'N/A',
                'Industry': 'N/A'
            })
    
    return pd.DataFrame(info_list)


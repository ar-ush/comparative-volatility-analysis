import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
import warnings
import os

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame


class DataPipeline:
    """
    Research-grade financial data loader and aligner.
    
    Mathematical Requirements:
    - Price series must be positive
    - Timestamps must be monotonic increasing
    - Missing data handled via forward-fill with staleness checks
    
    Computational Complexity:
    - Alignment: O(N log N) for sorting + O(NK) for forward-fill
    - N = union of all timestamps, K = number of assets
    """
    
    def __init__(self, max_stale_days: int = 5):
        """
        Parameters:
        -----------
        max_stale_days : int
            Maximum allowed staleness in forward-fill (trading days)
            Typical: 5 days accounts for long weekends
        """
        self.max_stale_days = max_stale_days
        self.metadata = {}
        
    def load_single_asset(self, 
                          filepath: str, 
                          asset_name: str,
                          date_col: str = 'Date',
                          price_col: str = 'Close') -> pd.Series:
        """
        Load single asset price series with validation.
        
        Mathematical Validation:
        - Prices > 0 (requirement for log-returns)
        - No duplicate timestamps
        - Monotonic time index
        
        Returns:
        --------
        pd.Series : Price series indexed by datetime
        """
        try:
            df = pd.read_csv(filepath, parse_dates=[date_col])
        except Exception as e:
            raise IOError(f"Failed to load {filepath}: {e}")
        
        # Validation 1: Required columns exist
        if price_col not in df.columns:
            raise ValueError(f"Column '{price_col}' not found in {filepath}")
        
        # Validation 2: Positive prices
        prices = df[price_col].values
        if np.any(prices <= 0):
            n_invalid = np.sum(prices <= 0)
            raise ValueError(f"{asset_name}: {n_invalid} non-positive prices detected")
        
        # Validation 3: No NaN in prices
        if np.any(np.isnan(prices)):
            n_nan = np.sum(np.isnan(prices))
            warnings.warn(f"{asset_name}: {n_nan} NaN prices detected, dropping rows")
            df = df.dropna(subset=[price_col])
        
        # Create time series
        df = df.set_index(date_col)
        df = df.sort_index()  # Ensure monotonic
        
        # Validation 4: No duplicate timestamps
        if df.index.duplicated().any():
            n_dup = df.index.duplicated().sum()
            warnings.warn(f"{asset_name}: {n_dup} duplicate dates, keeping last")
            df = df[~df.index.duplicated(keep='last')]
        
        series = df[price_col]
        
        # Store metadata
        self.metadata[asset_name] = {
            'n_obs': len(series),
            'start': series.index[0],
            'end': series.index[-1],
            'mean_price': np.mean(prices),
            'price_range': (np.min(prices), np.max(prices))
        }
        
        return series
    
    def align_multiple_assets(self, 
                              price_dict: Dict[str, pd.Series],
                              method: str = 'union') -> pd.DataFrame:
        """
        Align multiple price series to common time grid.
        
        Mathematical Strategy:
        - Union grid: T = union of all timestamps
        - Forward-fill: S_k(t_i) = S_k(max{t_j in T_k : t_j < t_i})
        - Staleness check: flag if forward-fill exceeds max_stale_days
        
        Parameters:
        -----------
        price_dict : Dict[str, pd.Series]
            Dictionary of asset_name -> price_series
        method : str
            'union': use all available dates (forward-fill)
            'intersection': use only dates present in all series (no fill)
        
        Returns:
        --------
        pd.DataFrame : Aligned prices (assets as columns)
        """
        if len(price_dict) == 0:
            raise ValueError("Empty price dictionary")
        
        # Combine all series
        df = pd.DataFrame(price_dict)
        
        if method == 'union':
            # Forward fill with staleness check
            df_filled = df.fillna(method='ffill')
            
            # Check staleness for each asset
            for col in df.columns:
                # Find gaps
                is_original = ~df[col].isna()
                is_filled = ~df_filled[col].isna()
                is_forward_filled = is_filled & ~is_original
                
                if is_forward_filled.any():
                    # Calculate staleness duration
                    gaps = self._find_gaps(is_original, df.index)
                    max_gap_days = max([gap for _, gap in gaps]) if gaps else 0
                    
                    if max_gap_days > self.max_stale_days:
                        warnings.warn(
                            f"{col}: Maximum forward-fill gap = {max_gap_days} days "
                            f"exceeds threshold ({self.max_stale_days}). "
                            f"Consider alternative handling."
                        )
                    
                    n_filled = is_forward_filled.sum()
                    pct_filled = 100 * n_filled / len(df)
                    print(f"{col}: Forward-filled {n_filled} observations ({pct_filled:.1f}%)")
            
            df = df_filled
            
        elif method == 'intersection':
            # Keep only rows with all assets present
            df = df.dropna()
            print(f"Intersection: {len(df)} observations remain")
        else:
            raise ValueError(f"Unknown method: {method}")
        
        # Final validation: no NaN remaining
        if df.isna().any().any():
            raise ValueError("NaN values remain after alignment")
        
        # Final validation: all prices positive
        if (df <= 0).any().any():
            raise ValueError("Non-positive prices after alignment")
        
        return df
    
    def _find_gaps(self, is_present: pd.Series, index: pd.DatetimeIndex) -> List[Tuple[int, int]]:
        """
        Find gaps in time series (consecutive False values).
        
        Returns:
        --------
        List of (gap_start_idx, gap_duration_days)
        """
        gaps = []
        in_gap = False
        gap_start = None
        
        for i, present in enumerate(is_present):
            if not present and not in_gap:
                # Start of gap
                in_gap = True
                gap_start = i
            elif present and in_gap:
                # End of gap
                gap_days = (index[i] - index[gap_start]).days
                gaps.append((gap_start, gap_days))
                in_gap = False
        
        return gaps
    
    def validate_aligned_data(self, df: pd.DataFrame) -> Dict[str, any]:
        """
        Compute validation statistics for aligned data.
        
        Returns:
        --------
        Dict with:
        - n_assets: number of assets
        - n_obs: number of observations
        - date_range: (start, end)
        - missing_pct: percentage of missing data before fill
        - price_stats: mean, std, min, max per asset
        """
        stats = {
            'n_assets': len(df.columns),
            'n_obs': len(df),
            'date_range': (df.index[0], df.index[-1]),
            'duration_days': (df.index[-1] - df.index[0]).days,
            'asset_stats': {}
        }
        
        for col in df.columns:
            prices = df[col].values
            stats['asset_stats'][col] = {
                'mean': np.mean(prices),
                'std': np.std(prices),
                'min': np.min(prices),
                'max': np.max(prices),
                'cv': np.std(prices) / np.mean(prices)  # Coefficient of variation
            }
        
        return stats


def download_alpaca_data(tickers: List[str],
                         api_key: str,
                         api_secret: str,
                         start_date: str = '2020-01-01',
                         end_date: str = '2024-12-31',
                         output_dir: str = './data') -> Dict[str, str]:
    """
    Download data from Alpaca Markets.
    
    Parameters:
    -----------
    tickers : List[str]
        List of ticker symbols (use ETFs for indices: SPY, DIA, QQQ)
    api_key : str
        Alpaca API key
    api_secret : str
        Alpaca API secret
    start_date : str
        Start date in 'YYYY-MM-DD' format
    end_date : str
        End date in 'YYYY-MM-DD' format
    output_dir : str
        Directory to save CSV files
        
    Returns:
    --------
    Dict[ticker -> filepath]
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize Alpaca client
    client = StockHistoricalDataClient(api_key, api_secret)
    
    filepaths = {}
    
    print("Downloading data from Alpaca...")
    for ticker in tickers:
        try:
            request_params = StockBarsRequest(
                symbol_or_symbols=ticker,
                timeframe=TimeFrame.Day,
                start=start_date,
                end=end_date
            )
            
            bars = client.get_stock_bars(request_params)
            df = bars.df
            
            # Reset index to get timestamp as column
            df = df.reset_index()
            
            # Rename columns to match expected format
            df = df.rename(columns={'timestamp': 'Date', 'close': 'Close'})
            
            # Save to CSV (only Date and Close columns)
            filepath = os.path.join(output_dir, f'{ticker}.csv')
            df[['Date', 'Close']].to_csv(filepath, index=False)
            
            print(f"  {ticker}: Downloaded {len(df)} bars -> {filepath}")
            filepaths[ticker] = filepath
            
        except Exception as e:
            warnings.warn(f"Failed to download {ticker}: {e}")
    
    return filepaths


# =============================================================================
# MAIN EXECUTION: STAGE 1
# =============================================================================

if __name__ == "__main__":
    # Your Alpaca API credentials
    API_KEY = 'your_api_key'  # Replace with your actual API key
    API_SECRET = 'your_secret_key'  # Replace with your actual API secret
    
    # Define asset universe
    # Note: Alpaca doesn't support index symbols like ^GSPC
    # Use ETFs instead: SPY for S&P500, DIA for Dow, QQQ for Nasdaq
    equity_tickers = ['SPY', 'DIA', 'QQQ']  # S&P500, Dow, Nasdaq proxies
    fx_tickers = ['FXE', 'FXY', 'FXB']      # EUR, JPY, GBP
    rates_tickers = ['SHY', 'IEF', 'TLT']   # 1-3Y, 7-10Y, 20+Y Treasuries
    
    all_tickers = equity_tickers + fx_tickers + rates_tickers
    
    print("=" * 80)
    print("STAGE 1: DATA GATHERING (ALPACA)")
    print("=" * 80)
    
    # Download data
    filepaths = download_alpaca_data(
        tickers=all_tickers,
        api_key=API_KEY,
        api_secret=API_SECRET,
        start_date='2020-01-01',
        end_date='2024-12-31',
        output_dir='./data'
    )
    
    # Initialize pipeline
    pipeline = DataPipeline(max_stale_days=5)
    
    print("\n" + "=" * 80)
    print("LOADING INDIVIDUAL ASSETS")
    print("=" * 80)
    
    price_dict = {}
    for ticker, filepath in filepaths.items():
        try:
            series = pipeline.load_single_asset(filepath, ticker, price_col='Close')
            price_dict[ticker] = series
            meta = pipeline.metadata[ticker]
            print(f"\n{ticker}:")
            print(f"  Observations: {meta['n_obs']}")
            print(f"  Date range: {meta['start'].date()} to {meta['end'].date()}")
            print(f"  Price range: [{meta['price_range'][0]:.2f}, {meta['price_range'][1]:.2f}]")
        except Exception as e:
            print(f"\nError loading {ticker}: {e}")
    
    # Align
    print("\n" + "=" * 80)
    print("ALIGNING MULTIPLE ASSETS")
    print("=" * 80)
    
    df_aligned = pipeline.align_multiple_assets(price_dict, method='union')
    
    # Validate
    print("\n" + "=" * 80)
    print("VALIDATION STATISTICS")
    print("=" * 80)
    
    stats = pipeline.validate_aligned_data(df_aligned)
    print(f"\nNumber of assets: {stats['n_assets']}")
    print(f"Number of observations: {stats['n_obs']}")
    print(f"Date range: {stats['date_range'][0].date()} to {stats['date_range'][1].date()}")
    print(f"Duration: {stats['duration_days']} days")
    
    print("\nPer-asset statistics:")
    for ticker, asset_stats in stats['asset_stats'].items():
        print(f"\n{ticker}:")
        print(f"  Mean price: {asset_stats['mean']:.2f}")
        print(f"  Std dev: {asset_stats['std']:.2f}")
        print(f"  Coefficient of variation: {asset_stats['cv']:.3f}")
    
    # Save aligned data
    output_path = './data/aligned_prices.csv'
    df_aligned.to_csv(output_path)
    print(f"\n{'=' * 80}")
    print(f"Aligned data saved to: {output_path}")
    print(f"{'=' * 80}")
    
    # Validation checklist
    print("\n" + "=" * 80)
    print("VALIDATION CHECKLIST")
    print("=" * 80)
    
    checks = {
        'All prices > 0': (df_aligned > 0).all().all(),
        'No NaN values': ~df_aligned.isna().any().any(),
        'Monotonic timestamps': df_aligned.index.is_monotonic_increasing,
        'At least 500 obs/asset': len(df_aligned) >= 500,
    }
    
    for check_name, passed in checks.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status}: {check_name}")
    
    if all(checks.values()):
        print("\n" + "=" * 80)
        print("STAGE 1 COMPLETE - READY FOR STAGE 2")
        print("=" * 80)
    else:
        print("\n" + "=" * 80)
        print("WARNING: SOME VALIDATION CHECKS FAILED")
        print("=" * 80)
import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional
from scipy import stats
import warnings


class ReturnCalculator:
    """
    Research-grade log-return calculator with distributional diagnostics.
    
    Mathematical Framework:
    - Log-returns: r_t = log(S_t / S_{t-1})
    - Robust outlier detection via modified Z-score
    - Distributional analysis: skewness, kurtosis, normality tests
    
    Computational Complexity:
    - Return computation: O(N) where N = number of observations
    - Diagnostics: O(N log N) for sorting (median, quantiles)
    """
    
    def __init__(self, 
                 outlier_threshold: float = 3.5,
                 min_obs: int = 100):
        """
        Parameters:
        -----------
        outlier_threshold : float
            Modified Z-score threshold for flagging outliers
            Default: 3.5 (approximately 99.95% coverage)
        min_obs : int
            Minimum observations required for valid statistics
        """
        self.outlier_threshold = outlier_threshold
        self.min_obs = min_obs
        self.return_stats = {}
        
    def compute_log_returns(self, prices: pd.DataFrame) -> pd.DataFrame:
        """
        Compute log-returns from price series.
        
        Mathematical Formula:
        r_t = log(S_t / S_{t-1}) = log(S_t) - log(S_{t-1})
        
        Parameters:
        -----------
        prices : pd.DataFrame
            Price series (rows = dates, columns = assets)
            
        Returns:
        --------
        pd.DataFrame : Log-returns (one row shorter than prices)
        """
        if len(prices) < 2:
            raise ValueError("Need at least 2 observations to compute returns")
        
        # Validate positive prices
        if (prices <= 0).any().any():
            raise ValueError("Non-positive prices detected")
        
        # Compute log-returns: r_t = log(S_t) - log(S_{t-1})
        # Equivalent to: log(S_t / S_{t-1})
        log_prices = np.log(prices.values)
        log_returns = np.diff(log_prices, axis=0)
        
        # Create DataFrame with appropriate index
        returns = pd.DataFrame(
            log_returns,
            index=prices.index[1:],  # First observation lost
            columns=prices.columns
        )
        
        print(f"Computed log-returns: {len(returns)} observations")
        print(f"First observation lost due to differencing")
        
        return returns
    
    def detect_outliers(self, 
                       returns: pd.DataFrame) -> Dict[str, np.ndarray]:
        """
        Detect outliers using modified Z-score (robust to heavy tails).
        
        Mathematical Formula:
        Z_mod = 0.6745 * (r - median(r)) / MAD
        where MAD = median(|r - median(r)|)
        
        Flag if |Z_mod| > threshold
        
        Parameters:
        -----------
        returns : pd.DataFrame
            Return series
            
        Returns:
        --------
        Dict[asset_name -> boolean array indicating outliers]
        """
        outliers = {}
        
        for col in returns.columns:
            r = returns[col].values
            
            # Compute median and MAD (median absolute deviation)
            median_r = np.median(r)
            mad = np.median(np.abs(r - median_r))
            
            # Avoid division by zero (constant series)
            if mad < 1e-10:
                warnings.warn(f"{col}: MAD ≈ 0, skipping outlier detection")
                outliers[col] = np.zeros(len(r), dtype=bool)
                continue
            
            # Modified Z-score
            # 0.6745 = Φ^(-1)(0.75) for consistency with standard deviation
            z_mod = 0.6745 * (r - median_r) / mad
            
            # Flag outliers
            is_outlier = np.abs(z_mod) > self.outlier_threshold
            outliers[col] = is_outlier
            
            n_outliers = np.sum(is_outlier)
            pct_outliers = 100 * n_outliers / len(r)
            
            if n_outliers > 0:
                print(f"{col}: {n_outliers} outliers detected ({pct_outliers:.2f}%)")
                # Report extreme values
                outlier_vals = r[is_outlier]
                print(f"  Outlier range: [{np.min(outlier_vals):.4f}, {np.max(outlier_vals):.4f}]")
        
        return outliers
    
    def compute_distribution_stats(self, 
                                   returns: pd.DataFrame) -> Dict[str, Dict]:
        """
        Compute distributional statistics for each asset.
        
        Statistics computed:
        - Mean, std, median
        - Skewness (3rd moment)
        - Excess kurtosis (4th moment - 3)
        - Min, max
        - Jarque-Bera test for normality
        
        Returns:
        --------
        Dict[asset_name -> stats_dict]
        """
        stats_dict = {}
        
        for col in returns.columns:
            r = returns[col].values
            
            if len(r) < self.min_obs:
                warnings.warn(f"{col}: Only {len(r)} observations, skipping stats")
                continue
            
            # Basic moments
            mean = np.mean(r)
            std = np.std(r, ddof=1)  # Bessel correction
            median = np.median(r)
            
            # Higher moments (use scipy for numerical stability)
            skew = stats.skew(r, bias=False)
            kurt_excess = stats.kurtosis(r, bias=False)  # Excess kurtosis (- 3)
            
            # Extremes
            min_ret = np.min(r)
            max_ret = np.max(r)
            
            # Normality test (Jarque-Bera)
            # H0: data is normally distributed
            # JB = (n/6) * (S^2 + (K^2)/4) ~ χ²(2)
            jb_stat, jb_pvalue = stats.jarque_bera(r)
            
            # Annualized statistics (assuming 252 trading days)
            mean_annual = mean * 252
            vol_annual = std * np.sqrt(252)
            sharpe_annual = mean_annual / vol_annual if vol_annual > 0 else 0
            
            stats_dict[col] = {
                'n_obs': len(r),
                'mean': mean,
                'std': std,
                'median': median,
                'skewness': skew,
                'excess_kurtosis': kurt_excess,
                'min': min_ret,
                'max': max_ret,
                'jarque_bera_stat': jb_stat,
                'jarque_bera_pvalue': jb_pvalue,
                'is_normal': jb_pvalue > 0.05,  # 5% significance
                'mean_annual': mean_annual,
                'vol_annual': vol_annual,
                'sharpe_annual': sharpe_annual
            }
        
        self.return_stats = stats_dict
        return stats_dict
    
    def demean_returns(self, returns: pd.DataFrame) -> pd.DataFrame:
        """
        Demean returns (subtract unconditional mean).
        
        Mathematical Formula:
        r̃_t = r_t - (1/T) Σ r_t
        
        Note: For daily data, mean ≈ 0, so this has minimal effect.
        Kept for mathematical completeness.
        
        Parameters:
        -----------
        returns : pd.DataFrame
            Raw returns
            
        Returns:
        --------
        pd.DataFrame : Demeaned returns
        """
        means = returns.mean(axis=0)
        demeaned = returns - means
        
        print("\nDemeaning returns:")
        for col in returns.columns:
            print(f"{col}: mean = {means[col]:.6f}")
        
        return demeaned
    
    def standardize_returns(self, returns: pd.DataFrame) -> pd.DataFrame:
        """
        Standardize returns to zero mean and unit variance.
        
        Mathematical Formula:
        z_t = (r_t - μ) / σ
        
        WARNING: Only use for cross-sectional comparison.
        DO NOT use standardized returns for GARCH estimation.
        
        Parameters:
        -----------
        returns : pd.DataFrame
            Raw returns
            
        Returns:
        --------
        pd.DataFrame : Standardized returns
        """
        warnings.warn(
            "Standardized returns destroy heteroskedasticity. "
            "Use ONLY for visualization/comparison, NOT for GARCH modeling."
        )
        
        means = returns.mean(axis=0)
        stds = returns.std(axis=0, ddof=1)
        
        standardized = (returns - means) / stds
        
        return standardized
    
    def print_summary(self):
        """
        Print summary statistics for all assets.
        """
        if not self.return_stats:
            print("No statistics computed yet. Run compute_distribution_stats() first.")
            return
        
        print("\n" + "=" * 80)
        print("RETURN DISTRIBUTION SUMMARY")
        print("=" * 80)
        
        for asset, stats in self.return_stats.items():
            print(f"\n{asset}:")
            print(f"  Observations: {stats['n_obs']}")
            print(f"  Mean (daily): {stats['mean']:.6f}  |  Std (daily): {stats['std']:.6f}")
            print(f"  Mean (annual): {stats['mean_annual']:.4f}  |  Vol (annual): {stats['vol_annual']:.4f}")
            print(f"  Sharpe ratio: {stats['sharpe_annual']:.4f}")
            print(f"  Skewness: {stats['skewness']:.4f}  |  Excess kurtosis: {stats['excess_kurtosis']:.4f}")
            print(f"  Range: [{stats['min']:.6f}, {stats['max']:.6f}]")
            print(f"  Jarque-Bera p-value: {stats['jarque_bera_pvalue']:.4f}  " +
                  f"{'(Normal)' if stats['is_normal'] else '(Non-normal)'}")


# =============================================================================
# MAIN EXECUTION: STAGE 2
# =============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("STAGE 2: LOG RETURNS AND NORMALIZATION")
    print("=" * 80)
    
    # Load aligned prices from Stage 1
    try:
        df_prices = pd.read_csv('./data/aligned_prices.csv', index_col=0, parse_dates=True)
        print(f"\nLoaded aligned prices: {df_prices.shape}")
    except FileNotFoundError:
        raise FileNotFoundError(
            "aligned_prices.csv not found. Run Stage 1 first."
        )
    
    # Initialize calculator
    calc = ReturnCalculator(outlier_threshold=3.5, min_obs=100)
    
    # Compute log-returns
    print("\n" + "=" * 80)
    print("COMPUTING LOG-RETURNS")
    print("=" * 80)
    
    df_returns = calc.compute_log_returns(df_prices)
    
    # Detect outliers
    print("\n" + "=" * 80)
    print("OUTLIER DETECTION")
    print("=" * 80)
    
    outliers = calc.detect_outliers(df_returns)
    
    # Compute distribution statistics
    print("\n" + "=" * 80)
    print("DISTRIBUTION DIAGNOSTICS")
    print("=" * 80)
    
    stats = calc.compute_distribution_stats(df_returns)
    calc.print_summary()
    
    # Demean returns (for GARCH modeling)
    print("\n" + "=" * 80)
    print("DEMEANING RETURNS")
    print("=" * 80)
    
    df_returns_demeaned = calc.demean_returns(df_returns)
    
    # Save outputs
    df_returns.to_csv('./data/returns.csv')
    df_returns_demeaned.to_csv('./data/returns_demeaned.csv')
    
    print("\n" + "=" * 80)
    print("OUTPUTS SAVED")
    print("=" * 80)
    print("  returns.csv: Raw log-returns")
    print("  returns_demeaned.csv: Demeaned returns (for GARCH)")
    
    # Validation checklist
    print("\n" + "=" * 80)
    print("VALIDATION CHECKLIST")
    print("=" * 80)
    
    checks = {
        'Returns have no NaN': ~df_returns.isna().any().any(),
        'Demeaned returns have zero mean': np.allclose(df_returns_demeaned.mean(), 0, atol=1e-10),
        'All assets show excess kurtosis > 0': all(s['excess_kurtosis'] > 0 for s in stats.values()),
        'Most assets fail normality test': sum(not s['is_normal'] for s in stats.values()) > len(stats) / 2,
    }
    
    for check_name, passed in checks.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status}: {check_name}")
    
    # Expected observations
    print("\n" + "=" * 80)
    print("EXPECTED STYLIZED FACTS")
    print("=" * 80)
    print("✓ Excess kurtosis > 0 → Heavy tails (leptokurtic)")
    print("✓ Skewness ≠ 0 → Asymmetric distribution")
    print("✓ Jarque-Bera rejects normality → Non-Gaussian")
    print("✓ Mean ≈ 0 for daily data")
    
    if all(checks.values()):
        print("\n" + "=" * 80)
        print("STAGE 2 COMPLETE - READY FOR STAGE 3 (EWMA)")
        print("=" * 80)
    else:
        print("\n" + "=" * 80)
        print("WARNING: SOME VALIDATION CHECKS FAILED")
        print("=" * 80)
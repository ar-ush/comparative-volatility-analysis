import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional
import warnings


class EWMAEstimator:
    """
    Exponentially Weighted Moving Average (EWMA) volatility and covariance estimator.
    
    Mathematical Framework:
    - Variance forecast: σ²_{t+1} = λ σ²_t + (1-λ) r²_t
    - Covariance forecast: σ_{ij,t+1} = λ σ_{ij,t} + (1-λ) r_{i,t} r_{j,t}
    - RiskMetrics standard: λ = 0.94 (daily), λ = 0.97 (monthly)
    
    Computational Complexity:
    - Variance: O(NT) where N = assets, T = time periods
    - Covariance: O(N²T) for full covariance matrix
    
    References:
    - RiskMetrics (1996) Technical Document, J.P. Morgan
    - Engle (2002) "Dynamic Conditional Correlation"
    """
    
    def __init__(self, decay_factor: float = 0.94):
        """
        Parameters:
        -----------
        decay_factor : float
            Exponential decay λ ∈ (0, 1)
            - λ = 0.94: RiskMetrics daily standard (half-life ≈ 11 days)
            - λ = 0.97: monthly standard (half-life ≈ 23 days)
            - Higher λ → slower adaptation, smoother estimates
        """
        if not 0 < decay_factor < 1:
            raise ValueError(f"decay_factor must be in (0, 1), got {decay_factor}")
        
        self.lambda_ = decay_factor
        self.half_life = -np.log(2) / np.log(decay_factor)
        
        print(f"EWMA initialized with λ = {decay_factor:.4f}")
        print(f"Effective half-life: {self.half_life:.1f} days")
        print(f"95% weight on last {-np.log(0.05)/np.log(1/decay_factor):.0f} observations")
        
        self.volatilities = None
        self.covariances = None
        self.correlations = None
        
    def estimate_variance(self, returns: pd.DataFrame) -> pd.DataFrame:
        """
        Estimate conditional variance using EWMA recursion.
        
        Mathematical Formula:
        σ²_{t+1} = λ σ²_t + (1-λ) r²_t
        
        Initialization:
        σ²_1 = sample variance (unconditional estimate)
        
        Parameters:
        -----------
        returns : pd.DataFrame
            Demeaned returns (T × N)
            
        Returns:
        --------
        pd.DataFrame : Conditional variance forecasts (T × N)
        """
        T, N = returns.shape
        
        # Initialize with sample variance
        var_current = returns.var(axis=0, ddof=1).values  # (N,)
        
        # Storage for variance forecasts
        variances = np.zeros((T, N))
        variances[0, :] = var_current
        
        # EWMA recursion
        r_squared = returns.values ** 2  # (T, N)
        
        for t in range(1, T):
            var_current = self.lambda_ * var_current + (1 - self.lambda_) * r_squared[t-1, :]
            variances[t, :] = var_current
        
        # Convert to DataFrame
        df_var = pd.DataFrame(
            variances,
            index=returns.index,
            columns=[f'{col}_var' for col in returns.columns]
        )
        
        self.volatilities = np.sqrt(df_var)  # Store volatilities (std dev)
        
        print(f"\nComputed EWMA variances for {N} assets over {T} periods")
        
        return df_var
    
    def estimate_covariance(self, returns: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """
        Estimate conditional covariance matrix using EWMA.
        
        Mathematical Formula:
        Σ_{t+1} = λ Σ_t + (1-λ) r_t r_t'
        
        where r_t is (N × 1) return vector at time t
        
        Initialization:
        Σ_1 = sample covariance matrix
        
        Parameters:
        -----------
        returns : pd.DataFrame
            Demeaned returns (T × N)
            
        Returns:
        --------
        Dict with:
        - 'covariances': List of (N × N) covariance matrices at each time
        - 'correlations': List of (N × N) correlation matrices at each time
        """
        T, N = returns.shape
        r = returns.values  # (T, N)
        
        # Initialize with sample covariance
        cov_current = np.cov(r, rowvar=False, ddof=1)  # (N, N)
        
        # Storage
        covariances = np.zeros((T, N, N))
        correlations = np.zeros((T, N, N))
        
        covariances[0, :, :] = cov_current
        correlations[0, :, :] = self._cov_to_corr(cov_current)
        
        # EWMA recursion
        for t in range(1, T):
            # Outer product: r_t r_t'
            outer = np.outer(r[t-1, :], r[t-1, :])  # (N, N)
            
            # Update: Σ_{t+1} = λ Σ_t + (1-λ) r_t r_t'
            cov_current = self.lambda_ * cov_current + (1 - self.lambda_) * outer
            
            covariances[t, :, :] = cov_current
            correlations[t, :, :] = self._cov_to_corr(cov_current)
        
        self.covariances = covariances
        self.correlations = correlations
        
        print(f"\nComputed EWMA covariance matrices: {T} time periods, {N}×{N} matrices")
        
        # Return last covariance/correlation as DataFrames
        last_cov = pd.DataFrame(
            covariances[-1, :, :],
            index=returns.columns,
            columns=returns.columns
        )
        
        last_corr = pd.DataFrame(
            correlations[-1, :, :],
            index=returns.columns,
            columns=returns.columns
        )
        
        return {
            'covariances': covariances,
            'correlations': correlations,
            'last_covariance': last_cov,
            'last_correlation': last_corr
        }
    
    def _cov_to_corr(self, cov_matrix: np.ndarray) -> np.ndarray:
        """
        Convert covariance matrix to correlation matrix.
        
        Formula:
        ρ_{ij} = σ_{ij} / (σ_i σ_j)
        
        Parameters:
        -----------
        cov_matrix : np.ndarray (N × N)
            Covariance matrix
            
        Returns:
        --------
        np.ndarray (N × N) : Correlation matrix
        """
        std_dev = np.sqrt(np.diag(cov_matrix))  # (N,)
        
        # Avoid division by zero
        std_dev = np.maximum(std_dev, 1e-10)
        
        # Correlation: ρ = σ / (σ_i σ_j)
        corr = cov_matrix / np.outer(std_dev, std_dev)
        
        # Numerical stability: clip to [-1, 1]
        corr = np.clip(corr, -1, 1)
        
        return corr
    
    def get_volatility_time_series(self, asset: str) -> pd.Series:
        """
        Extract volatility time series for single asset.
        
        Parameters:
        -----------
        asset : str
            Asset name
            
        Returns:
        --------
        pd.Series : Volatility forecast series
        """
        if self.volatilities is None:
            raise ValueError("Run estimate_variance() first")
        
        col_name = f'{asset}_var'
        if col_name not in self.volatilities.columns:
            raise ValueError(f"Asset {asset} not found")
        
        return self.volatilities[col_name]
    
    def get_correlation_time_series(self, asset1: str, asset2: str) -> pd.Series:
        """
        Extract pairwise correlation time series.
        
        Parameters:
        -----------
        asset1, asset2 : str
            Asset names
            
        Returns:
        --------
        pd.Series : Correlation forecast series
        """
        if self.correlations is None:
            raise ValueError("Run estimate_covariance() first")
        
        # Find indices
        assets = [col.replace('_var', '') for col in self.volatilities.columns]
        idx1 = assets.index(asset1)
        idx2 = assets.index(asset2)
        
        # Extract correlation time series
        corr_series = self.correlations[:, idx1, idx2]
        
        return pd.Series(
            corr_series,
            index=self.volatilities.index,
            name=f'corr_{asset1}_{asset2}'
        )
    
    def compute_portfolio_variance(self, 
                                   weights: np.ndarray,
                                   t: Optional[int] = -1) -> float:
        """
        Compute portfolio variance at time t.
        
        Formula:
        σ²_p,t = w' Σ_t w
        
        Parameters:
        -----------
        weights : np.ndarray (N,)
            Portfolio weights (must sum to 1)
        t : int
            Time index (-1 = last period)
            
        Returns:
        --------
        float : Portfolio variance
        """
        if self.covariances is None:
            raise ValueError("Run estimate_covariance() first")
        
        if not np.isclose(np.sum(weights), 1.0, atol=1e-6):
            warnings.warn(f"Weights sum to {np.sum(weights):.6f}, not 1.0")
        
        cov_matrix = self.covariances[t, :, :]  # (N, N)
        
        # σ²_p = w' Σ w
        port_var = weights @ cov_matrix @ weights
        
        return port_var
    
    def compute_conditional_beta(self, 
                                asset: str,
                                market: str,
                                t: Optional[int] = -1) -> float:
        """
        Compute conditional beta at time t.
        
        Formula:
        β_{i,t} = Cov(r_i, r_m)_t / Var(r_m)_t
        
        Parameters:
        -----------
        asset : str
            Asset name
        market : str
            Market benchmark name
        t : int
            Time index (-1 = last period)
            
        Returns:
        --------
        float : Conditional beta
        """
        if self.covariances is None:
            raise ValueError("Run estimate_covariance() first")
        
        # Find indices
        assets = [col.replace('_var', '') for col in self.volatilities.columns]
        idx_asset = assets.index(asset)
        idx_market = assets.index(market)
        
        cov_matrix = self.covariances[t, :, :]
        
        # β = Cov(i, m) / Var(m)
        cov_im = cov_matrix[idx_asset, idx_market]
        var_m = cov_matrix[idx_market, idx_market]
        
        beta = cov_im / var_m
        
        return beta
    
    def print_summary_statistics(self, returns: pd.DataFrame):
        """
        Print summary statistics of EWMA estimates.
        """
        if self.volatilities is None:
            print("Run estimate_variance() first")
            return
        
        print("\n" + "=" * 80)
        print("EWMA VOLATILITY SUMMARY")
        print("=" * 80)
        
        for col in returns.columns:
            vol = self.volatilities[f'{col}_var'].values
            
            print(f"\n{col}:")
            print(f"  Mean volatility: {np.mean(vol):.6f} ({np.mean(vol)*np.sqrt(252):.4f} annualized)")
            print(f"  Std of volatility: {np.std(vol):.6f}")
            print(f"  Min volatility: {np.min(vol):.6f}")
            print(f"  Max volatility: {np.max(vol):.6f}")
            print(f"  Current volatility: {vol[-1]:.6f}")
        
        if self.correlations is not None:
            print("\n" + "=" * 80)
            print("EWMA CORRELATION SUMMARY (Last Period)")
            print("=" * 80)
            
            last_corr = self.correlations[-1, :, :]
            N = last_corr.shape[0]
            
            # Off-diagonal correlations
            off_diag = []
            for i in range(N):
                for j in range(i+1, N):
                    off_diag.append(last_corr[i, j])
            
            print(f"\nMean correlation: {np.mean(off_diag):.4f}")
            print(f"Min correlation: {np.min(off_diag):.4f}")
            print(f"Max correlation: {np.max(off_diag):.4f}")
            print(f"Std of correlations: {np.std(off_diag):.4f}")


# =============================================================================
# MAIN EXECUTION: STAGE 3
# =============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("STAGE 3: EWMA VOLATILITY AND COVARIANCE")
    print("=" * 80)
    
    # Load demeaned returns from Stage 2
    try:
        df_returns = pd.read_csv('./data/returns_demeaned.csv', index_col=0, parse_dates=True)
        print(f"\nLoaded demeaned returns: {df_returns.shape}")
    except FileNotFoundError:
        raise FileNotFoundError(
            "returns_demeaned.csv not found. Run Stage 2 first."
        )
    
    # Initialize EWMA estimator
    print("\n" + "=" * 80)
    print("INITIALIZING EWMA ESTIMATOR")
    print("=" * 80)
    
    ewma = EWMAEstimator(decay_factor=0.94)
    
    # Estimate variances
    print("\n" + "=" * 80)
    print("ESTIMATING CONDITIONAL VARIANCES")
    print("=" * 80)
    
    df_variances = ewma.estimate_variance(df_returns)
    
    # Estimate covariances
    print("\n" + "=" * 80)
    print("ESTIMATING CONDITIONAL COVARIANCES")
    print("=" * 80)
    
    cov_results = ewma.estimate_covariance(df_returns)
    
    # Print summary
    ewma.print_summary_statistics(df_returns)
    
    # Display last correlation matrix
    print("\n" + "=" * 80)
    print("LATEST CORRELATION MATRIX")
    print("=" * 80)
    print("\n", cov_results['last_correlation'].round(4))
    
    # Example: Compute portfolio metrics
    print("\n" + "=" * 80)
    print("PORTFOLIO VARIANCE EXAMPLE (Equal Weights)")
    print("=" * 80)
    
    N = len(df_returns.columns)
    equal_weights = np.ones(N) / N
    
    port_var = ewma.compute_portfolio_variance(equal_weights, t=-1)
    port_vol = np.sqrt(port_var)
    port_vol_annual = port_vol * np.sqrt(252)
    
    print(f"\nEqual-weighted portfolio:")
    print(f"  Daily volatility: {port_vol:.6f}")
    print(f"  Annualized volatility: {port_vol_annual:.4f} ({port_vol_annual*100:.2f}%)")
    
    # Example: Conditional beta
    print("\n" + "=" * 80)
    print("CONDITIONAL BETA EXAMPLE")
    print("=" * 80)
    
    if 'SPY' in df_returns.columns and 'QQQ' in df_returns.columns:
        beta_qqq_spy = ewma.compute_conditional_beta('QQQ', 'SPY', t=-1)
        print(f"\nβ(QQQ | SPY) at last period: {beta_qqq_spy:.4f}")
        print(f"Interpretation: QQQ moves {beta_qqq_spy:.2f}% for each 1% move in SPY")
    
    # Save outputs
    print("\n" + "=" * 80)
    print("SAVING OUTPUTS")
    print("=" * 80)
    
    # Save volatilities
    volatilities_df = ewma.volatilities
    volatilities_df.to_csv('./data/ewma_volatilities.csv')
    print("  ewma_volatilities.csv: Time-varying volatility forecasts")
    
    # Save last covariance/correlation
    cov_results['last_covariance'].to_csv('./data/ewma_covariance_latest.csv')
    cov_results['last_correlation'].to_csv('./data/ewma_correlation_latest.csv')
    print("  ewma_covariance_latest.csv: Latest covariance matrix")
    print("  ewma_correlation_latest.csv: Latest correlation matrix")
    
    # Validation checklist
    print("\n" + "=" * 80)
    print("VALIDATION CHECKLIST")
    print("=" * 80)
    
    checks = {
        'All variances > 0': np.all(df_variances.values > 0),
        'Correlation matrix is symmetric': np.allclose(
            cov_results['last_correlation'].values,
            cov_results['last_correlation'].values.T,
            atol=1e-10
        ),
        'Diagonal correlations = 1': np.allclose(
            np.diag(cov_results['last_correlation'].values),
            1.0,
            atol=1e-6
        ),
        'All correlations in [-1, 1]': np.all(
            np.abs(cov_results['last_correlation'].values) <= 1.0 + 1e-6
        ),
        'Covariance matrix is positive semi-definite': np.all(
            np.linalg.eigvals(cov_results['last_covariance'].values) >= -1e-10
        )
    }
    
    for check_name, passed in checks.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status}: {check_name}")
    
    if all(checks.values()):
        print("\n" + "=" * 80)
        print("STAGE 3 COMPLETE - READY FOR STAGE 4 (GARCH)")
        print("=" * 80)
    else:
        print("\n" + "=" * 80)
        print("WARNING: SOME VALIDATION CHECKS FAILED")
        print("=" * 80)
# Stage 4: GARCH(1,1) Modeling

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional
from scipy import stats, optimize
import warnings


class GARCHEstimator:
    """
    GARCH(1,1) univariate volatility model with Maximum Likelihood Estimation.
    
    Mathematical Model:
    - Mean equation: r_t = μ + ε_t
    - Variance equation: σ²_t = ω + α ε²_{t-1} + β σ²_{t-1}
    
    Constraints:
    - ω > 0 (positive baseline variance)
    - α ≥ 0, β ≥ 0 (non-negativity)
    - α + β < 1 (covariance stationarity)
    
    Computational Complexity:
    - MLE: O(T × iterations) where T = time periods
    - Each iteration: O(T) for likelihood evaluation
    """
    
    def __init__(self):
        self.params = {}
        self.fitted_variance = None
        self.standardized_residuals = None
        self.log_likelihood = None
        self.convergence_info = {}
        
    def estimate(self, 
                 returns: pd.Series,
                 initial_params: Optional[np.ndarray] = None) -> Dict:
        """
        Estimate GARCH(1,1) parameters via Maximum Likelihood.
        
        Parameters:
        -----------
        returns : pd.Series
            Return series (should be demeaned)
        initial_params : np.ndarray, optional
            Starting values [ω, α, β]. If None, use smart initialization.
            
        Returns:
        --------
        Dict with keys: omega, alpha, beta, persistence, log_likelihood
        """
        r = returns.values
        T = len(r)
        
        # Smart initialization if not provided
        if initial_params is None:
            sample_var = np.var(r, ddof=1)
            initial_params = np.array([
                0.01 * sample_var,  # ω: small baseline
                0.05,                # α: ARCH effect
                0.90                 # β: persistence (typical for financial data)
            ])
        
        # Parameter bounds
        # ω > 0, α ≥ 0, β ≥ 0
        bounds = [
            (1e-8, None),  # ω
            (0, 0.999),     # α
            (0, 0.999)      # β
        ]
        
        # Constraint: α + β < 1 (stationarity)
        constraints = {
            'type': 'ineq',
            'fun': lambda x: 0.9999 - x[1] - x[2]  # α + β < 1
        }
        
        # Minimize negative log-likelihood
        print(f"Estimating GARCH(1,1) for {returns.name}...")
        result = optimize.minimize(
            fun=lambda params: -self._log_likelihood(params, r),
            x0=initial_params,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': 1000, 'ftol': 1e-9}
        )
        
        # Store convergence info
        self.convergence_info = {
            'success': result.success,
            'message': result.message,
            'n_iterations': result.nit,
            'final_ll': -result.fun
        }
        
        if not result.success:
            warnings.warn(
                f"GARCH optimization did not converge: {result.message}\n"
                f"Consider different initial values or data preprocessing."
            )
        
        # Extract parameters
        omega, alpha, beta = result.x
        
        self.params = {
            'omega': omega,
            'alpha': alpha,
            'beta': beta,
            'persistence': alpha + beta,
            'unconditional_var': omega / (1 - alpha - beta) if (alpha + beta) < 1 else np.nan
        }
        
        self.log_likelihood = -result.fun
        
        # Compute fitted variance series
        self.fitted_variance = self._compute_variance_series(result.x, r)
        
        # Compute standardized residuals
        # z_t = ε_t / σ_t = r_t / σ_t (assuming zero mean)
        self.standardized_residuals = r / np.sqrt(self.fitted_variance)
        
        print(f"  Converged: {result.success}")
        print(f"  ω = {omega:.6f}, α = {alpha:.6f}, β = {beta:.6f}")
        print(f"  Persistence (α+β) = {alpha + beta:.6f}")
        print(f"  Log-likelihood = {self.log_likelihood:.2f}")
        
        return self.params
    
    def _log_likelihood(self, params: np.ndarray, returns: np.ndarray) -> float:
        """
        Compute log-likelihood for GARCH(1,1).
        
        Log-likelihood:
        LL = -0.5 * Σ [log(2π) + log(σ²_t) + r²_t / σ²_t]
        
        Parameters:
        -----------
        params : np.ndarray [ω, α, β]
        returns : np.ndarray (T,)
        
        Returns:
        --------
        float : Log-likelihood value
        """
        variance = self._compute_variance_series(params, returns)
        
        # Avoid log(0) or division by zero
        variance = np.maximum(variance, 1e-10)
        
        # Log-likelihood
        ll = -0.5 * np.sum(
            np.log(2 * np.pi) + np.log(variance) + (returns ** 2) / variance
        )
        
        return ll
    
    def _compute_variance_series(self, params: np.ndarray, returns: np.ndarray) -> np.ndarray:
        """
        Compute conditional variance series σ²_t.
        
        Recursion:
        σ²_t = ω + α ε²_{t-1} + β σ²_{t-1}
        
        Initialization:
        σ²_1 = unconditional variance = ω / (1 - α - β)
        or sample variance if parameters invalid
        
        Parameters:
        -----------
        params : np.ndarray [ω, α, β]
        returns : np.ndarray (T,)
        
        Returns:
        --------
        np.ndarray (T,) : Variance series
        """
        omega, alpha, beta = params
        T = len(returns)
        
        variance = np.zeros(T)
        
        # Initialize with unconditional variance (or sample variance)
        persistence = alpha + beta
        if persistence < 1:
            variance[0] = omega / (1 - persistence)
        else:
            variance[0] = np.var(returns, ddof=1)
        
        # GARCH recursion
        for t in range(1, T):
            variance[t] = omega + alpha * (returns[t-1] ** 2) + beta * variance[t-1]
            
            # Safety: ensure variance stays positive
            variance[t] = max(variance[t], 1e-10)
        
        return variance
    
    def compute_diagnostics(self) -> Dict:
        """
        Compute diagnostic statistics for model validation.
        
        Returns:
        --------
        Dict with:
        - ljung_box_resid: Test on standardized residuals (no autocorr expected)
        - ljung_box_resid_sq: Test on squared residuals (no autocorr expected)
        - jarque_bera: Normality test on residuals
        - mean_resid: Should be ≈ 0
        - var_resid: Should be ≈ 1
        """
        if self.standardized_residuals is None:
            raise ValueError("Run estimate() first")
        
        z = self.standardized_residuals
        z_sq = z ** 2
        
        # Import statsmodels for Ljung-Box
        try:
            from statsmodels.stats.diagnostic import acorr_ljungbox
            
            # Test on standardized residuals (should show no autocorrelation)
            lb_z = acorr_ljungbox(z, lags=[10, 20], return_df=True)
            
            # Test on squared residuals (should show no autocorrelation if GARCH captured all)
            lb_z_sq = acorr_ljungbox(z_sq, lags=[10, 20], return_df=True)
            
            ljung_box_results = {
                'resid_lag10_stat': lb_z['lb_stat'].iloc[0],
                'resid_lag10_pval': lb_z['lb_pvalue'].iloc[0],
                'resid_sq_lag10_stat': lb_z_sq['lb_stat'].iloc[0],
                'resid_sq_lag10_pval': lb_z_sq['lb_pvalue'].iloc[0]
            }
        except ImportError:
            warnings.warn("statsmodels not installed, skipping Ljung-Box tests")
            ljung_box_results = {}
        
        # Jarque-Bera normality test
        jb_stat, jb_pval = stats.jarque_bera(z)
        
        # Basic moments
        mean_z = np.mean(z)
        var_z = np.var(z, ddof=1)
        skew_z = stats.skew(z, bias=False)
        kurt_z = stats.kurtosis(z, bias=False)
        
        diagnostics = {
            'mean_standardized_resid': mean_z,
            'var_standardized_resid': var_z,
            'skewness': skew_z,
            'excess_kurtosis': kurt_z,
            'jarque_bera_stat': jb_stat,
            'jarque_bera_pval': jb_pval,
            **ljung_box_results
        }
        
        return diagnostics
    
    def print_diagnostics(self):
        """Print diagnostic test results."""
        diag = self.compute_diagnostics()
        
        print("\n" + "=" * 80)
        print("GARCH DIAGNOSTIC TESTS")
        print("=" * 80)
        
        print(f"\nStandardized Residuals (should be N(0,1)):")
        print(f"  Mean: {diag['mean_standardized_resid']:.6f} (expect ≈ 0)")
        print(f"  Variance: {diag['var_standardized_resid']:.6f} (expect ≈ 1)")
        print(f"  Skewness: {diag['skewness']:.4f}")
        print(f"  Excess Kurtosis: {diag['excess_kurtosis']:.4f}")
        
        print(f"\nJarque-Bera Normality Test:")
        print(f"  Statistic: {diag['jarque_bera_stat']:.4f}")
        print(f"  P-value: {diag['jarque_bera_pval']:.4f}")
        if diag['jarque_bera_pval'] > 0.05:
            print(f"  ✓ Cannot reject normality (p > 0.05)")
        else:
            print(f"  ✗ Reject normality (p < 0.05) - typical for financial data")
        
        if 'resid_lag10_pval' in diag:
            print(f"\nLjung-Box Test (Standardized Residuals, lag=10):")
            print(f"  Statistic: {diag['resid_lag10_stat']:.4f}")
            print(f"  P-value: {diag['resid_lag10_pval']:.4f}")
            if diag['resid_lag10_pval'] > 0.05:
                print(f"  ✓ No autocorrelation detected (p > 0.05)")
            else:
                print(f"  ✗ Autocorrelation detected (p < 0.05)")
            
            print(f"\nLjung-Box Test (Squared Residuals, lag=10):")
            print(f"  Statistic: {diag['resid_sq_lag10_stat']:.4f}")
            print(f"  P-value: {diag['resid_sq_lag10_pval']:.4f}")
            if diag['resid_sq_lag10_pval'] > 0.05:
                print(f"  ✓ No remaining ARCH effects (p > 0.05)")
            else:
                print(f"  ✗ Remaining ARCH effects (p < 0.05) - model may be misspecified")


def compare_garch_ewma(garch_vol: np.ndarray, 
                       ewma_vol: np.ndarray,
                       dates: pd.DatetimeIndex,
                       asset_name: str) -> Dict:
    """
    Compare GARCH and EWMA volatility estimates.
    
    Parameters:
    -----------
    garch_vol : np.ndarray
        GARCH volatility estimates
    ewma_vol : np.ndarray
        EWMA volatility estimates
    dates : pd.DatetimeIndex
        Time index
    asset_name : str
        Asset name for reporting
        
    Returns:
    --------
    Dict with comparison metrics
    """
    # Align lengths (GARCH and EWMA may have different initialization)
    min_len = min(len(garch_vol), len(ewma_vol))
    garch_vol = garch_vol[-min_len:]
    ewma_vol = ewma_vol[-min_len:]
    dates = dates[-min_len:]
    
    # Correlation
    correlation = np.corrcoef(garch_vol, ewma_vol)[0, 1]
    
    # Mean absolute difference
    mad = np.mean(np.abs(garch_vol - ewma_vol))
    
    # Relative difference
    rel_diff = mad / np.mean(garch_vol)
    
    # Which is more volatile?
    mean_garch = np.mean(garch_vol)
    mean_ewma = np.mean(ewma_vol)
    
    comparison = {
        'correlation': correlation,
        'mean_abs_diff': mad,
        'relative_diff_pct': rel_diff * 100,
        'mean_garch_vol': mean_garch,
        'mean_ewma_vol': mean_ewma,
        'garch_higher': mean_garch > mean_ewma
    }
    
    print("\n" + "=" * 80)
    print(f"GARCH vs EWMA COMPARISON: {asset_name}")
    print("=" * 80)
    print(f"  Correlation: {correlation:.4f}")
    print(f"  Mean absolute difference: {mad:.6f}")
    print(f"  Relative difference: {rel_diff * 100:.2f}%")
    print(f"  Mean GARCH volatility: {mean_garch:.6f}")
    print(f"  Mean EWMA volatility: {mean_ewma:.6f}")
    
    if correlation > 0.9:
        print(f"  ✓ Very high correlation - models agree strongly")
    elif correlation > 0.7:
        print(f"  → Moderate correlation - some differences in dynamics")
    else:
        print(f"  ✗ Low correlation - models capture different features")
    
    return comparison


# =============================================================================
# MAIN EXECUTION: STAGE 4
# =============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("STAGE 4: GARCH(1,1) MODELING")
    print("=" * 80)
    
    # Load demeaned returns from Stage 2
    try:
        df_returns = pd.read_csv('./data/returns_demeaned.csv', index_col=0, parse_dates=True)
        print(f"\nLoaded demeaned returns: {df_returns.shape}")
    except FileNotFoundError:
        raise FileNotFoundError(
            "returns_demeaned.csv not found. Run Stage 2 first."
        )
    
    # Load EWMA volatilities from Stage 3 for comparison
    try:
        df_ewma_vol = pd.read_csv('./data/ewma_volatilities.csv', index_col=0, parse_dates=True)
        print(f"Loaded EWMA volatilities: {df_ewma_vol.shape}")
    except FileNotFoundError:
        warnings.warn("EWMA volatilities not found. Comparison will be skipped.")
        df_ewma_vol = None
    
    # Estimate GARCH for each asset
    print("\n" + "=" * 80)
    print("ESTIMATING GARCH(1,1) FOR EACH ASSET")
    print("=" * 80)
    
    garch_results = {}
    garch_volatilities = pd.DataFrame(index=df_returns.index)
    
    for asset in df_returns.columns:
        print(f"\n{'-' * 80}")
        print(f"Asset: {asset}")
        print(f"{'-' * 80}")
        
        # Estimate GARCH
        garch = GARCHEstimator()
        params = garch.estimate(df_returns[asset])
        
        # Store results
        garch_results[asset] = {
            'estimator': garch,
            'params': params,
            'diagnostics': garch.compute_diagnostics()
        }
        
        # Store volatility series
        garch_volatilities[f'{asset}_garch'] = np.sqrt(garch.fitted_variance)
        
        # Print diagnostics
        garch.print_diagnostics()
        
        # Compare with EWMA if available
        if df_ewma_vol is not None and f'{asset}_var' in df_ewma_vol.columns:
            garch_vol = np.sqrt(garch.fitted_variance)
            ewma_vol = df_ewma_vol[f'{asset}_var'].values
            
            comparison = compare_garch_ewma(
                garch_vol, ewma_vol, df_returns.index, asset
            )
            garch_results[asset]['ewma_comparison'] = comparison
    
    # Save GARCH volatilities
    print("\n" + "=" * 80)
    print("SAVING OUTPUTS")
    print("=" * 80)
    
    garch_volatilities.to_csv('./data/garch_volatilities.csv')
    print("  garch_volatilities.csv: GARCH volatility forecasts")
    
    # Save parameter estimates
    params_df = pd.DataFrame({
        asset: results['params'] 
        for asset, results in garch_results.items()
    }).T
    params_df.to_csv('./data/garch_parameters.csv')
    print("  garch_parameters.csv: Estimated GARCH parameters")
    
    # Summary statistics
    print("\n" + "=" * 80)
    print("PARAMETER SUMMARY ACROSS ASSETS")
    print("=" * 80)
    print("\n", params_df.round(6))
    
    print("\n" + "=" * 80)
    print("KEY OBSERVATIONS")
    print("=" * 80)
    print(f"  Mean persistence (α+β): {params_df['persistence'].mean():.4f}")
    print(f"  Range: [{params_df['persistence'].min():.4f}, {params_df['persistence'].max():.4f}]")
    print(f"  → High persistence indicates volatility clustering")
    
    print(f"\n  Mean α (ARCH effect): {params_df['alpha'].mean():.4f}")
    print(f"  Mean β (GARCH effect): {params_df['beta'].mean():.4f}")
    print(f"  → β > α indicates past variance matters more than past shocks")
    
    # Validation checklist
    print("\n" + "=" * 80)
    print("VALIDATION CHECKLIST")
    print("=" * 80)
    
    checks = {
        'All models converged': all(r['estimator'].convergence_info['success'] for r in garch_results.values()),
        'All persistence < 1': all(r['params']['persistence'] < 1 for r in garch_results.values()),
        'All ω > 0': all(r['params']['omega'] > 0 for r in garch_results.values()),
        'Mean standardized resid ≈ 0': all(
            abs(r['diagnostics']['mean_standardized_resid']) < 0.1 
            for r in garch_results.values()
        ),
        'Var standardized resid ≈ 1': all(
            0.8 < r['diagnostics']['var_standardized_resid'] < 1.2 
            for r in garch_results.values()
        )
    }
    
    for check_name, passed in checks.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status}: {check_name}")
    
    if all(checks.values()):
        print("\n" + "=" * 80)
        print("STAGE 4 COMPLETE - READY FOR STAGE 5 (DCC-GARCH)")
        print("=" * 80)
    else:
        print("\n" + "=" * 80)
        print("WARNING: SOME VALIDATION CHECKS FAILED")
        print("=" * 80)
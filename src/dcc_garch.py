# Stage 5: DCC-GARCH (Dynamic Conditional Correlation)

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional, List
from scipy import optimize
from scipy.linalg import sqrtm, inv
import warnings
import matplotlib.pyplot as plt
import seaborn as sns

from .garch import GARCHEstimator  # For univariate GARCH
from .ewma import EWMAEstimator    # For initial covariance

class DCCGARCHEstimator:
    """
    Dynamic Conditional Correlation GARCH (DCC-GARCH) Model.
    
    Two-Step Estimation (Engle 2002):
    
    Step 1: Univariate GARCH(1,1) for each asset
        r_{i,t} = σ_{i,t} * z_{i,t}
        σ²_{i,t} = ω_i + α_i ε²_{i,t-1} + β_i σ²_{i,t-1}
    
    Step 2: DCC for time-varying correlations
        Q_t = (1 - a - b) * Q̄ + a * (z_{t-1} z'_{t-1}) + b * Q_{t-1}
        R_t = diag(Q_t)^(-1/2) * Q_t * diag(Q_t)^(-1/2)
    
    where:
        - z_t = standardized residuals from Step 1
        - Q̄ = unconditional correlation of z_t
        - R_t = dynamic correlation matrix
        - a, b = DCC parameters (a + b < 1)
    
    References:
        - Engle (2002) "Dynamic Conditional Correlation"
        - Engle & Sheppard (2001) "Theoretical and Empirical Properties of DCC"
    """
    
    def __init__(self):
        """Initialize DCC-GARCH estimator."""
        self.garch_params = {}
        self.dcc_params = {}
        self.standardized_residuals = None
        self.H_t = None  # Conditional covariance matrices
        self.R_t = None  # Conditional correlation matrices
        self.Q_t = None  # Q_t matrices
        self.log_likelihood = None
        self.convergence_info = {}
        
    def estimate(self, 
                 returns: pd.DataFrame,
                 garch_results: Optional[Dict] = None) -> Dict:
        """
        Estimate DCC-GARCH via two-step procedure.
        
        Parameters:
        -----------
        returns : pd.DataFrame
            Demeaned returns (T × N)
        garch_results : Dict, optional
            Pre-estimated univariate GARCH results from Stage 4
            If None, estimate GARCH(1,1) for each asset
            
        Returns:
        --------
        Dict with DCC parameters and diagnostics
        """
        T, N = returns.shape
        
        print("=" * 80)
        print("DCC-GARCH ESTIMATION")
        print("=" * 80)
        
        # =====================================================================
        # STEP 1: UNIVARIATE GARCH FOR EACH ASSET
        # =====================================================================
        print("\nStep 1: Univariate GARCH(1,1) estimation")
        print("-" * 80)
        
        if garch_results is None:
            # Estimate GARCH for each asset
            from scipy import optimize
            
            D_t = np.zeros((T, N))  # Conditional volatilities
            standardized_residuals = np.zeros((T, N))
            
            for i, asset in enumerate(returns.columns):
                print(f"\nEstimating GARCH for {asset}...")
                
                r = returns[asset].values
                
                # Initialize parameters
                sample_var = np.var(r, ddof=1)
                initial_params = np.array([0.01 * sample_var, 0.05, 0.90])
                
                # Optimize
                result = optimize.minimize(
                    fun=lambda p: -self._garch_log_likelihood(p, r),
                    x0=initial_params,
                    method='SLSQP',
                    bounds=[(1e-8, None), (0, 0.999), (0, 0.999)],
                    constraints={'type': 'ineq', 'fun': lambda x: 0.9999 - x[1] - x[2]}
                )
                
                omega, alpha, beta = result.x
                self.garch_params[asset] = {
                    'omega': omega,
                    'alpha': alpha,
                    'beta': beta,
                    'persistence': alpha + beta
                }
                
                # Compute conditional variance
                variance = self._compute_garch_variance(result.x, r)
                D_t[:, i] = np.sqrt(variance)
                
                # Standardized residuals
                standardized_residuals[:, i] = r / D_t[:, i]
                
                print(f"  ω={omega:.6f}, α={alpha:.6f}, β={beta:.6f}")
        
        else:
            # Use pre-estimated GARCH results
            print("Using pre-estimated GARCH results from Stage 4")
            
            D_t = np.zeros((T, N))
            standardized_residuals = np.zeros((T, N))
            
            for i, asset in enumerate(returns.columns):
                if asset in garch_results:
                    estimator = garch_results[asset]['estimator']
                    self.garch_params[asset] = estimator.params
                    D_t[:, i] = np.sqrt(estimator.fitted_variance)
                    standardized_residuals[:, i] = estimator.standardized_residuals
                else:
                    raise ValueError(f"No GARCH results for {asset}")
        
        self.standardized_residuals = pd.DataFrame(
            standardized_residuals,
            index=returns.index,
            columns=returns.columns
        )
        
        # =====================================================================
        # STEP 2: DCC ESTIMATION
        # =====================================================================
        print("\n" + "=" * 80)
        print("Step 2: DCC correlation dynamics")
        print("-" * 80)
        
        # Unconditional correlation of standardized residuals
        Q_bar = np.corrcoef(standardized_residuals, rowvar=False)  # (N, N)
        
        print(f"\nUnconditional correlation matrix Q̄:")
        print(pd.DataFrame(Q_bar, index=returns.columns, columns=returns.columns).round(4))
        
        # Initialize DCC parameters
        # a + b < 1 for stationarity
        initial_dcc_params = np.array([0.01, 0.95])  # [a, b]
        
        # Estimate DCC parameters via MLE
        print("\nEstimating DCC parameters (a, b)...")
        
        result = optimize.minimize(
            fun=lambda params: -self._dcc_log_likelihood(params, standardized_residuals, Q_bar, D_t),
            x0=initial_dcc_params,
            method='SLSQP',
            bounds=[(1e-8, 0.999), (1e-8, 0.999)],
            constraints={'type': 'ineq', 'fun': lambda x: 0.9999 - x[0] - x[1]},
            options={'maxiter': 500, 'ftol': 1e-8}
        )
        
        self.convergence_info = {
            'success': result.success,
            'message': result.message,
            'n_iterations': result.nit,
            'final_ll': -result.fun
        }
        
        if not result.success:
            warnings.warn(f"DCC optimization failed: {result.message}")
        
        a, b = result.x
        self.dcc_params = {
            'a': a,
            'b': b,
            'persistence': a + b,
            'Q_bar': Q_bar
        }
        
        print(f"\nDCC Parameters:")
        print(f"  a (alpha) = {a:.6f}")
        print(f"  b (beta)  = {b:.6f}")
        print(f"  Persistence (a+b) = {a + b:.6f}")
        
        # Compute time-varying correlations
        Q_t, R_t = self._compute_dcc_correlations(
            standardized_residuals, Q_bar, a, b
        )
        
        self.Q_t = Q_t  # (T, N, N)
        self.R_t = R_t  # (T, N, N)
        
        # Compute conditional covariance matrices
        # H_t = D_t * R_t * D_t
        self.H_t = np.zeros((T, N, N))
        for t in range(T):
            D_t_matrix = np.diag(D_t[t, :])
            self.H_t[t, :, :] = D_t_matrix @ R_t[t, :, :] @ D_t_matrix
        
        self.log_likelihood = -result.fun
        
        print(f"\nLog-likelihood: {self.log_likelihood:.4f}")
        print(f"Convergence: {result.success}")
        
        return {
            'garch_params': self.garch_params,
            'dcc_params': self.dcc_params,
            'log_likelihood': self.log_likelihood
        }
    
    def _garch_log_likelihood(self, params: np.ndarray, returns: np.ndarray) -> float:
        """Log-likelihood for univariate GARCH(1,1)."""
        variance = self._compute_garch_variance(params, returns)
        variance = np.maximum(variance, 1e-10)
        
        ll = -0.5 * np.sum(
            np.log(2 * np.pi) + np.log(variance) + (returns ** 2) / variance
        )
        return ll
    
    def _compute_garch_variance(self, params: np.ndarray, returns: np.ndarray) -> np.ndarray:
        """Compute GARCH variance series."""
        omega, alpha, beta = params
        T = len(returns)
        variance = np.zeros(T)
        
        persistence = alpha + beta
        variance[0] = omega / (1 - persistence) if persistence < 1 else np.var(returns, ddof=1)
        
        for t in range(1, T):
            variance[t] = omega + alpha * (returns[t-1] ** 2) + beta * variance[t-1]
            variance[t] = max(variance[t], 1e-10)
        
        return variance
    
    def _dcc_log_likelihood(self, params: np.ndarray, 
                           standardized_residuals: np.ndarray,
                           Q_bar: np.ndarray,
                           D_t: np.ndarray) -> float:
        """
        Log-likelihood for DCC component.
        
        LL = -0.5 * Σ_t [log|R_t| + z'_t R_t^(-1) z_t]
        """
        a, b = params
        T, N = standardized_residuals.shape
        
        # Compute Q_t and R_t
        Q_t, R_t = self._compute_dcc_correlations(standardized_residuals, Q_bar, a, b)
        
        # Compute log-likelihood
        ll = 0.0
        for t in range(T):
            R_t_inv = inv(R_t[t, :, :])
            z_t = standardized_residuals[t, :]
            
            # log|R_t|
            sign, logdet = np.linalg.slogdet(R_t[t, :, :])
            if sign <= 0:
                return -1e10  # Invalid correlation matrix
            
            # z'_t R_t^(-1) z_t
            quadratic_form = z_t @ R_t_inv @ z_t
            
            ll += -0.5 * (logdet + quadratic_form)
        
        return ll
    
    def _compute_dcc_correlations(self, standardized_residuals: np.ndarray,
                                 Q_bar: np.ndarray,
                                 a: float, b: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute dynamic conditional correlations.
        
        Q_t = (1-a-b) * Q̄ + a * (z_{t-1} z'_{t-1}) + b * Q_{t-1}
        R_t = diag(Q_t)^(-1/2) * Q_t * diag(Q_t)^(-1/2)
        """
        T, N = standardized_residuals.shape
        
        Q_t = np.zeros((T, N, N))
        R_t = np.zeros((T, N, N))
        
        # Initialize Q_0 = Q̄
        Q_t[0, :, :] = Q_bar.copy()
        R_t[0, :, :] = Q_bar.copy()  # Q̄ is already a correlation matrix
        
        # DCC recursion
        for t in range(1, T):
            z_prev = standardized_residuals[t-1, :]
            outer_product = np.outer(z_prev, z_prev)
            
            # Q_t = (1-a-b) * Q̄ + a * (z_{t-1} z'_{t-1}) + b * Q_{t-1}
            Q_t[t, :, :] = (1 - a - b) * Q_bar + a * outer_product + b * Q_t[t-1, :, :]
            
            # R_t = diag(Q_t)^(-1/2) * Q_t * diag(Q_t)^(-1/2)
            diag_Q = np.sqrt(np.diag(Q_t[t, :, :]))
            diag_Q = np.maximum(diag_Q, 1e-10)  # Avoid division by zero
            
            diag_Q_inv_sqrt = np.diag(1.0 / diag_Q)
            R_t[t, :, :] = diag_Q_inv_sqrt @ Q_t[t, :, :] @ diag_Q_inv_sqrt
            
            # Ensure valid correlation matrix (numerical stability)
            R_t[t, :, :] = np.clip(R_t[t, :, :], -1, 1)
            np.fill_diagonal(R_t[t, :, :], 1.0)
        
        return Q_t, R_t
    
    def get_correlation_time_series(self, asset1: str, asset2: str) -> pd.Series:
        """Extract pairwise dynamic correlation."""
        if self.R_t is None:
            raise ValueError("Run estimate() first")
        
        assets = self.standardized_residuals.columns.tolist()
        idx1 = assets.index(asset1)
        idx2 = assets.index(asset2)
        
        corr_series = self.R_t[:, idx1, idx2]
        
        return pd.Series(
            corr_series,
            index=self.standardized_residuals.index,
            name=f'DCC_{asset1}_{asset2}'
        )
    
    def get_covariance_matrix(self, t: int = -1) -> pd.DataFrame:
        """Get conditional covariance matrix at time t."""
        if self.H_t is None:
            raise ValueError("Run estimate() first")
        
        assets = self.standardized_residuals.columns.tolist()
        
        return pd.DataFrame(
            self.H_t[t, :, :],
            index=assets,
            columns=assets
        )
    
    def get_correlation_matrix(self, t: int = -1) -> pd.DataFrame:
        """Get conditional correlation matrix at time t."""
        if self.R_t is None:
            raise ValueError("Run estimate() first")
        
        assets = self.standardized_residuals.columns.tolist()
        
        return pd.DataFrame(
            self.R_t[t, :, :],
            index=assets,
            columns=assets
        )
    
    def plot_dynamic_correlations(self, figsize: Tuple[int, int] = (15, 10)):
        """Plot all pairwise dynamic correlations."""
        if self.R_t is None:
            raise ValueError("Run estimate() first")
        
        assets = self.standardized_residuals.columns.tolist()
        N = len(assets)
        n_pairs = N * (N - 1) // 2
        
        # Create subplots
        n_cols = 3
        n_rows = int(np.ceil(n_pairs / n_cols))
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        axes = axes.flatten()
        
        pair_idx = 0
        for i in range(N):
            for j in range(i+1, N):
                corr_series = self.get_correlation_time_series(assets[i], assets[j])
                
                axes[pair_idx].plot(corr_series.index, corr_series.values, linewidth=1.5)
                axes[pair_idx].axhline(y=corr_series.mean(), color='red', linestyle='--', 
                                      label=f'Mean: {corr_series.mean():.3f}')
                axes[pair_idx].set_title(f'{assets[i]} vs {assets[j]}')
                axes[pair_idx].set_ylabel('Correlation')
                axes[pair_idx].grid(True, alpha=0.3)
                axes[pair_idx].legend(fontsize=8)
                
                pair_idx += 1
        
        # Hide unused subplots
        for idx in range(pair_idx, len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        return fig
    
    def plot_correlation_heatmap(self, t: int = -1, figsize: Tuple[int, int] = (10, 8)):
        """Plot correlation matrix heatmap at time t."""
        corr_matrix = self.get_correlation_matrix(t)
        
        fig, ax = plt.subplots(figsize=figsize)
        
        sns.heatmap(corr_matrix, annot=True, fmt='.3f', cmap='RdBu_r', 
                   center=0, vmin=-1, vmax=1, square=True, ax=ax,
                   cbar_kws={'label': 'Correlation'})
        
        date_str = self.standardized_residuals.index[t].strftime('%Y-%m-%d')
        ax.set_title(f'Dynamic Conditional Correlation Matrix\n{date_str}')
        
        plt.tight_layout()
        return fig
    
    def compute_portfolio_variance(self, weights: np.ndarray, t: int = -1) -> float:
        """Compute portfolio variance using DCC covariance matrix."""
        H_t = self.H_t[t, :, :]
        port_var = weights @ H_t @ weights
        return port_var
    
    def compare_with_ewma(self, ewma_correlations: np.ndarray) -> Dict:
        """Compare DCC correlations with EWMA."""
        if self.R_t is None:
            raise ValueError("Run estimate() first")
        
        # Align lengths
        min_len = min(len(self.R_t), len(ewma_correlations))
        dcc_corr = self.R_t[-min_len:, :, :]
        ewma_corr = ewma_correlations[-min_len:, :, :]
        
        # Compute correlation of correlations (!)
        N = dcc_corr.shape[1]
        correlations = []
        
        for i in range(N):
            for j in range(i+1, N):
                dcc_series = dcc_corr[:, i, j]
                ewma_series = ewma_corr[:, i, j]
                
                corr = np.corrcoef(dcc_series, ewma_series)[0, 1]
                correlations.append(corr)
        
        mean_corr = np.mean(correlations)
        
        return {
            'mean_correlation': mean_corr,
            'min_correlation': np.min(correlations),
            'max_correlation': np.max(correlations)
        }


# =============================================================================
# MAIN EXECUTION: STAGE 5
# =============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("STAGE 5: DCC-GARCH (DYNAMIC CONDITIONAL CORRELATION)")
    print("=" * 80)
    
    # Load data
    try:
        df_returns = pd.read_csv('./data/returns_demeaned.csv', index_col=0, parse_dates=True)
        print(f"\nLoaded returns: {df_returns.shape}")
    except FileNotFoundError:
        raise FileNotFoundError("Run Stages 1-4 first")
    
    # Load Stage 4 GARCH results (optional, for faster execution)
    try:
        import pickle
        # Note: You'd need to save garch_results in Stage 4 as pickle
        # For now, we'll re-estimate
        garch_results = None
    except:
        garch_results = None
    
    # Initialize DCC-GARCH
    dcc = DCCGARCHEstimator()
    
    # Estimate DCC
    results = dcc.estimate(df_returns, garch_results=garch_results)
    
    # Display results
    print("\n" + "=" * 80)
    print("DCC-GARCH RESULTS SUMMARY")
    print("=" * 80)
    
    print("\nGARCH Parameters per Asset:")
    garch_df = pd.DataFrame(results['garch_params']).T
    print(garch_df.round(6))
    
    print("\nDCC Parameters:")
    print(f"  a (shock effect): {results['dcc_params']['a']:.6f}")
    print(f"  b (persistence):  {results['dcc_params']['b']:.6f}")
    print(f"  Total persistence: {results['dcc_params']['persistence']:.6f}")
    
    # Latest correlation matrix
    print("\n" + "=" * 80)
    print("LATEST CORRELATION MATRIX (DCC)")
    print("=" * 80)
    latest_corr = dcc.get_correlation_matrix(t=-1)
    print("\n", latest_corr.round(4))
    
    # Plot dynamic correlations
    print("\nGenerating dynamic correlation plots...")
    fig1 = dcc.plot_dynamic_correlations()
    fig1.savefig('./data/dcc_correlations_time_series.png', dpi=150, bbox_inches='tight')
    print("Saved: dcc_correlations_time_series.png")
    plt.close()
    
    # Plot correlation heatmap
    fig2 = dcc.plot_correlation_heatmap(t=-1)
    fig2.savefig('./data/dcc_correlation_heatmap_latest.png', dpi=150, bbox_inches='tight')
    print("Saved: dcc_correlation_heatmap_latest.png")
    plt.close()
    
    # Save correlation time series
    print("\nSaving correlation time series...")
    assets = df_returns.columns.tolist()
    corr_df = pd.DataFrame(index=df_returns.index)
    
    for i, asset1 in enumerate(assets):
        for j, asset2 in enumerate(assets):
            if i < j:
                corr_series = dcc.get_correlation_time_series(asset1, asset2)
                corr_df[f'{asset1}_{asset2}'] = corr_series
    
    corr_df.to_csv('./data/dcc_correlations_all.csv')
    print("Saved: dcc_correlations_all.csv")
    
    # Portfolio variance example
    print("\n" + "=" * 80)
    print("PORTFOLIO ANALYSIS WITH DCC")
    print("=" * 80)
    
    N = len(assets)
    equal_weights = np.ones(N) / N
    
    port_var_dcc = dcc.compute_portfolio_variance(equal_weights, t=-1)
    port_vol_dcc = np.sqrt(port_var_dcc)
    port_vol_annual = port_vol_dcc * np.sqrt(252)
    
    print(f"\nEqual-weighted portfolio:")
    print(f"  Daily volatility (DCC): {port_vol_dcc:.6f}")
    print(f"  Annualized volatility: {port_vol_annual:.4f} ({port_vol_annual*100:.2f}%)")
    
    # Compare with EWMA
    print("\n" + "=" * 80)
    print("COMPARISON: DCC vs EWMA")
    print("=" * 80)
    
    try:
        from .ewma import EWMAEstimator
        
        ewma = EWMAEstimator(decay_factor=0.94)
        ewma.estimate_covariance(df_returns)
        
        comparison = dcc.compare_with_ewma(ewma.correlations)
        
        print(f"\nCorrelation between DCC and EWMA correlations:")
        print(f"  Mean: {comparison['mean_correlation']:.4f}")
        print(f"  Range: [{comparison['min_correlation']:.4f}, {comparison['max_correlation']:.4f}]")
        
        if comparison['mean_correlation'] > 0.8:
            print("  ✓ DCC and EWMA show strong agreement")
        else:
            print("  → DCC captures dynamics differently from EWMA")
    
    except ImportError:
        print("EWMA comparison skipped (Stage 3 not available)")
    
    # Final summary
    print("\n" + "=" * 80)
    print("STAGE 5 COMPLETE")
    print("=" * 80)
    print("\nOutputs saved:")
    print("  - dcc_correlations_all.csv")
    print("  - dcc_correlations_time_series.png")
    print("  - dcc_correlation_heatmap_latest.png")
    
    print("\n" + "=" * 80)
    print("READY FOR STAGE 6: COMPARATIVE ANALYSIS & VISUALIZATION")
    print("=" * 80)
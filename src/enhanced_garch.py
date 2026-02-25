# Stage 4 Enhanced: GARCH(1,1) with Standard Errors, AIC/BIC, Forecasting, News Impact, and GJR-GARCH

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional, List
from scipy import stats, optimize
from scipy.linalg import inv
import warnings
import matplotlib.pyplot as plt

from .garch import GARCHEstimator  # Only if inheriting or reusing parts

class GARCHEstimatorEnhanced:
    """
    Enhanced GARCH(1,1) with:
    1. Standard errors via Hessian
    2. AIC/BIC information criteria
    3. Out-of-sample forecast evaluation
    4. News impact curves
    5. GJR-GARCH extension
    
    Mathematical Model:
    Standard GARCH(1,1): σ²_t = ω + α ε²_{t-1} + β σ²_{t-1}
    GJR-GARCH(1,1): σ²_t = ω + (α + γ·I_{t-1}) ε²_{t-1} + β σ²_{t-1}
    where I_{t-1} = 1 if ε_{t-1} < 0 (leverage effect)
    """
    
    def __init__(self, model_type: str = 'standard'):
        """
        Parameters:
        -----------
        model_type : str
            'standard' for GARCH(1,1)
            'gjr' for GJR-GARCH(1,1)
        """
        if model_type not in ['standard', 'gjr']:
            raise ValueError("model_type must be 'standard' or 'gjr'")
        
        self.model_type = model_type
        self.params = {}
        self.std_errors = {}
        self.fitted_variance = None
        self.standardized_residuals = None
        self.log_likelihood = None
        self.convergence_info = {}
        self.hessian = None
        self.aic = None
        self.bic = None
        
    def estimate(self, 
                 returns: pd.Series,
                 initial_params: Optional[np.ndarray] = None,
                 compute_std_errors: bool = True) -> Dict:
        """
        Estimate GARCH parameters via Maximum Likelihood with standard errors.
        
        Parameters:
        -----------
        returns : pd.Series
            Return series (demeaned)
        initial_params : np.ndarray, optional
            Starting values
        compute_std_errors : bool
            Whether to compute standard errors (requires Hessian inversion)
            
        Returns:
        --------
        Dict with parameters, standard errors, AIC, BIC
        """
        r = returns.values
        T = len(r)
        
        # Smart initialization
        if initial_params is None:
            sample_var = np.var(r, ddof=1)
            if self.model_type == 'standard':
                initial_params = np.array([0.01 * sample_var, 0.05, 0.90])
            else:  # gjr
                initial_params = np.array([0.01 * sample_var, 0.04, 0.03, 0.90])
        
        # Bounds and constraints
        if self.model_type == 'standard':
            bounds = [(1e-8, None), (0, 0.999), (0, 0.999)]
            constraints = {'type': 'ineq', 'fun': lambda x: 0.9999 - x[1] - x[2]}
        else:  # gjr
            bounds = [(1e-8, None), (0, 0.999), (0, 0.999), (0, 0.999)]
            # α + β + γ/2 < 1 (stationarity for GJR)
            constraints = {'type': 'ineq', 'fun': lambda x: 0.9999 - x[1] - x[3] - 0.5*x[2]}
        
        # MLE optimization
        print(f"Estimating {self.model_type.upper()}-GARCH(1,1) for {returns.name}...")
        result = optimize.minimize(
            fun=lambda params: -self._log_likelihood(params, r),
            x0=initial_params,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': 1000, 'ftol': 1e-9}
        )
        
        self.convergence_info = {
            'success': result.success,
            'message': result.message,
            'n_iterations': result.nit,
            'final_ll': -result.fun
        }
        
        if not result.success:
            warnings.warn(f"Optimization failed: {result.message}")
        
        # Extract parameters
        self.log_likelihood = -result.fun
        
        if self.model_type == 'standard':
            omega, alpha, beta = result.x
            self.params = {
                'omega': omega,
                'alpha': alpha,
                'beta': beta,
                'persistence': alpha + beta,
                'unconditional_var': omega / (1 - alpha - beta) if (alpha + beta) < 1 else np.nan
            }
        else:  # gjr
            omega, alpha, gamma, beta = result.x
            self.params = {
                'omega': omega,
                'alpha': alpha,
                'gamma': gamma,
                'beta': beta,
                'persistence': alpha + beta + 0.5*gamma,
                'unconditional_var': omega / (1 - alpha - beta - 0.5*gamma) if (alpha + beta + 0.5*gamma) < 1 else np.nan,
                'leverage_effect': gamma
            }
        
        # Compute fitted variance
        self.fitted_variance = self._compute_variance_series(result.x, r)
        self.standardized_residuals = r / np.sqrt(self.fitted_variance)
        
        # Compute information criteria
        k = len(result.x)  # Number of parameters
        self.aic = -2 * self.log_likelihood + 2 * k
        self.bic = -2 * self.log_likelihood + k * np.log(T)
        
        # Compute standard errors via Hessian
        if compute_std_errors:
            self._compute_standard_errors(result.x, r)
        
        self._print_estimation_results()
        
        return self.params
    
    def _log_likelihood(self, params: np.ndarray, returns: np.ndarray) -> float:
        """Compute log-likelihood."""
        variance = self._compute_variance_series(params, returns)
        variance = np.maximum(variance, 1e-10)
        
        ll = -0.5 * np.sum(
            np.log(2 * np.pi) + np.log(variance) + (returns ** 2) / variance
        )
        return ll
    
    def _compute_variance_series(self, params: np.ndarray, returns: np.ndarray) -> np.ndarray:
        """Compute conditional variance with GARCH or GJR recursion."""
        T = len(returns)
        variance = np.zeros(T)
        
        if self.model_type == 'standard':
            omega, alpha, beta = params
            persistence = alpha + beta
            variance[0] = omega / (1 - persistence) if persistence < 1 else np.var(returns, ddof=1)
            
            for t in range(1, T):
                variance[t] = omega + alpha * (returns[t-1] ** 2) + beta * variance[t-1]
                variance[t] = max(variance[t], 1e-10)
        
        else:  # gjr
            omega, alpha, gamma, beta = params
            persistence = alpha + beta + 0.5*gamma
            variance[0] = omega / (1 - persistence) if persistence < 1 else np.var(returns, ddof=1)
            
            for t in range(1, T):
                indicator = 1 if returns[t-1] < 0 else 0
                variance[t] = omega + (alpha + gamma * indicator) * (returns[t-1] ** 2) + beta * variance[t-1]
                variance[t] = max(variance[t], 1e-10)
        
        return variance
    
    def _compute_standard_errors(self, params: np.ndarray, returns: np.ndarray):
        """
        Compute standard errors using numerical Hessian.
        
        Standard errors = sqrt(diag(H^{-1}))
        where H is the Hessian of the negative log-likelihood
        """
        print("Computing standard errors via Hessian...")
        
        # Numerical Hessian via finite differences
        epsilon = 1e-5
        k = len(params)
        hessian = np.zeros((k, k))
        
        def neg_ll(p):
            return -self._log_likelihood(p, returns)
        
        # Compute Hessian using central differences
        for i in range(k):
            for j in range(i, k):
                params_pp = params.copy()
                params_pm = params.copy()
                params_mp = params.copy()
                params_mm = params.copy()
                
                params_pp[i] += epsilon
                params_pp[j] += epsilon
                params_pm[i] += epsilon
                params_pm[j] -= epsilon
                params_mp[i] -= epsilon
                params_mp[j] += epsilon
                params_mm[i] -= epsilon
                params_mm[j] -= epsilon
                
                hessian[i, j] = (neg_ll(params_pp) - neg_ll(params_pm) - 
                                neg_ll(params_mp) + neg_ll(params_mm)) / (4 * epsilon**2)
                hessian[j, i] = hessian[i, j]
        
        self.hessian = hessian
        
        # Invert Hessian to get covariance matrix
        try:
            cov_matrix = inv(hessian)
            std_errors = np.sqrt(np.diag(cov_matrix))
            
            if self.model_type == 'standard':
                self.std_errors = {
                    'omega': std_errors[0],
                    'alpha': std_errors[1],
                    'beta': std_errors[2]
                }
            else:  # gjr
                self.std_errors = {
                    'omega': std_errors[0],
                    'alpha': std_errors[1],
                    'gamma': std_errors[2],
                    'beta': std_errors[3]
                }
            
            print("✓ Standard errors computed successfully")
        except np.linalg.LinAlgError:
            warnings.warn("Hessian is singular, cannot compute standard errors")
            self.std_errors = {k: np.nan for k in self.params.keys() if k not in ['persistence', 'unconditional_var', 'leverage_effect']}
    
    def _print_estimation_results(self):
        """Print estimation results with standard errors and t-statistics."""
        print(f"\n{'=' * 80}")
        print(f"{self.model_type.upper()}-GARCH(1,1) ESTIMATION RESULTS")
        print(f"{'=' * 80}")
        
        print(f"\nConvergence: {self.convergence_info['success']}")
        print(f"Log-Likelihood: {self.log_likelihood:.4f}")
        print(f"AIC: {self.aic:.4f}")
        print(f"BIC: {self.bic:.4f}")
        
        print(f"\n{'Parameter':<15} {'Estimate':<12} {'Std Error':<12} {'t-stat':<10} {'p-value':<10}")
        print("-" * 80)
        
        for param_name in ['omega', 'alpha', 'gamma', 'beta']:
            if param_name in self.params:
                estimate = self.params[param_name]
                se = self.std_errors.get(param_name, np.nan)
                
                if not np.isnan(se) and se > 0:
                    t_stat = estimate / se
                    p_value = 2 * (1 - stats.t.cdf(abs(t_stat), df=len(self.standardized_residuals)-len(self.params)))
                    
                    sig = "***" if p_value < 0.01 else "**" if p_value < 0.05 else "*" if p_value < 0.1 else ""
                    print(f"{param_name:<15} {estimate:>11.6f} {se:>11.6f} {t_stat:>9.4f} {p_value:>9.4f} {sig}")
                else:
                    print(f"{param_name:<15} {estimate:>11.6f} {'N/A':<12} {'N/A':<10} {'N/A':<10}")
        
        print("\nSignificance codes: *** p<0.01, ** p<0.05, * p<0.1")
        
        if self.model_type == 'standard':
            print(f"\nPersistence (α+β): {self.params['persistence']:.6f}")
        else:
            print(f"\nPersistence (α+β+γ/2): {self.params['persistence']:.6f}")
            if 'leverage_effect' in self.params:
                se_gamma = self.std_errors.get('gamma', np.nan)
                if not np.isnan(se_gamma) and se_gamma > 0:
                    t_gamma = self.params['gamma'] / se_gamma
                    print(f"Leverage effect (γ): {self.params['gamma']:.6f} (t = {t_gamma:.4f})")
                    if t_gamma > 1.96:
                        print("  ✓ Significant leverage effect detected (asymmetric response)")
    
    def compute_diagnostics(self) -> Dict:
        """Compute diagnostic tests (same as before)."""
        if self.standardized_residuals is None:
            raise ValueError("Run estimate() first")
        
        z = self.standardized_residuals
        z_sq = z ** 2
        
        diagnostics = {
            'mean_standardized_resid': np.mean(z),
            'var_standardized_resid': np.var(z, ddof=1),
            'skewness': stats.skew(z, bias=False),
            'excess_kurtosis': stats.kurtosis(z, bias=False),
            'jarque_bera_stat': stats.jarque_bera(z)[0],
            'jarque_bera_pval': stats.jarque_bera(z)[1]
        }
        
        try:
            from statsmodels.stats.diagnostic import acorr_ljungbox
            lb_z = acorr_ljungbox(z, lags=[10], return_df=True)
            lb_z_sq = acorr_ljungbox(z_sq, lags=[10], return_df=True)
            
            diagnostics.update({
                'resid_lag10_pval': lb_z['lb_pvalue'].iloc[0],
                'resid_sq_lag10_pval': lb_z_sq['lb_pvalue'].iloc[0]
            })
        except ImportError:
            pass
        
        return diagnostics
    
    def plot_news_impact_curve(self, 
                               shock_range: Tuple[float, float] = (-0.05, 0.05),
                               n_points: int = 100,
                               current_vol: Optional[float] = None):
        """
        Plot news impact curve: how shocks affect next-period volatility.
        
        Parameters:
        -----------
        shock_range : tuple
            Range of shocks to plot
        n_points : int
            Number of points in the curve
        current_vol : float, optional
            Current volatility level (if None, use unconditional std)
        """
        if current_vol is None:
            current_vol = np.sqrt(self.params.get('unconditional_var', np.var(self.standardized_residuals)))
        
        current_var = current_vol ** 2
        shocks = np.linspace(shock_range[0], shock_range[1], n_points)
        next_vols = np.zeros(n_points)
        
        if self.model_type == 'standard':
            omega, alpha, beta = self.params['omega'], self.params['alpha'], self.params['beta']
            for i, shock in enumerate(shocks):
                next_var = omega + alpha * (shock ** 2) + beta * current_var
                next_vols[i] = np.sqrt(next_var)
        
        else:  # gjr
            omega = self.params['omega']
            alpha = self.params['alpha']
            gamma = self.params['gamma']
            beta = self.params['beta']
            
            for i, shock in enumerate(shocks):
                indicator = 1 if shock < 0 else 0
                next_var = omega + (alpha + gamma * indicator) * (shock ** 2) + beta * current_var
                next_vols[i] = np.sqrt(next_var)
        
        # Plot
        plt.figure(figsize=(10, 6))
        plt.plot(shocks * 100, next_vols * 100, linewidth=2, label=f'{self.model_type.upper()}-GARCH')
        plt.axhline(y=current_vol * 100, color='gray', linestyle='--', label='Current volatility')
        plt.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
        plt.xlabel('Shock Today (ε_t) [%]')
        plt.ylabel('Volatility Tomorrow (σ_{t+1}) [%]')
        plt.title(f'News Impact Curve: {self.model_type.upper()}-GARCH(1,1)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        return plt.gcf()
    
    def rolling_forecast(self, 
                        returns: pd.Series,
                        train_size: int = 250,
                        forecast_horizon: int = 1) -> pd.DataFrame:
        """
        Rolling window out-of-sample forecast.
        
        Parameters:
        -----------
        returns : pd.Series
            Full return series
        train_size : int
            Size of training window
        forecast_horizon : int
            Steps ahead to forecast
            
        Returns:
        --------
        pd.DataFrame with columns: date, actual_vol, forecast_vol
        """
        T = len(returns)
        results = []
        
        print(f"\nRolling forecast: train_size={train_size}, horizon={forecast_horizon}")
        
        for t in range(train_size, T - forecast_horizon):
            if (t - train_size) % 50 == 0:
                print(f"  Progress: {t-train_size}/{T-train_size-forecast_horizon}")
            
            # Train on window [t-train_size : t]
            train_data = returns.iloc[t-train_size:t]
            
            # Estimate model
            estimator = GARCHEstimatorEnhanced(model_type=self.model_type)
            estimator.estimate(train_data, compute_std_errors=False)
            
            # Forecast h-step ahead variance
            last_return = train_data.iloc[-1]
            last_var = estimator.fitted_variance[-1]
            
            forecast_var = self._forecast_variance(
                estimator.params, last_return, last_var, forecast_horizon
            )
            
            # Actual realized variance (proxy: squared return)
            actual_return = returns.iloc[t + forecast_horizon - 1]
            actual_var = actual_return ** 2
            
            results.append({
                'date': returns.index[t + forecast_horizon - 1],
                'actual_vol': np.sqrt(actual_var),
                'forecast_vol': np.sqrt(forecast_var),
                'actual_var': actual_var,
                'forecast_var': forecast_var
            })
        
        df_results = pd.DataFrame(results)
        df_results.set_index('date', inplace=True)
        
        return df_results
    
    def _forecast_variance(self, params: Dict, last_return: float, 
                          last_var: float, horizon: int) -> float:
        """Forecast variance h-steps ahead."""
        if self.model_type == 'standard':
            omega, alpha, beta = params['omega'], params['alpha'], params['beta']
            
            var_forecast = last_var
            for h in range(horizon):
                if h == 0:
                    var_forecast = omega + alpha * (last_return ** 2) + beta * var_forecast
                else:
                    # Multi-step: E[σ²_{t+h}] = ω(1 + (α+β) + ... + (α+β)^{h-1}) + (α+β)^h σ²_t
                    persistence = alpha + beta
                    if persistence < 0.9999:
                        var_forecast = params['unconditional_var'] + persistence**h * (var_forecast - params['unconditional_var'])
                    else:
                        var_forecast = var_forecast
        
        else:  # gjr
            omega = params['omega']
            alpha = params['alpha']
            gamma = params['gamma']
            beta = params['beta']
            
            # 1-step forecast
            indicator = 1 if last_return < 0 else 0
            var_forecast = omega + (alpha + gamma * indicator) * (last_return ** 2) + beta * last_var
            
            # Multi-step: use persistence (simplified)
            if horizon > 1:
                persistence = params['persistence']
                if persistence < 0.9999:
                    for h in range(1, horizon):
                        var_forecast = params['unconditional_var'] + persistence * (var_forecast - params['unconditional_var'])
        
        return var_forecast


def evaluate_forecasts(df_forecast: pd.DataFrame) -> Dict:
    """
    Evaluate forecast accuracy.
    
    Metrics:
    - RMSE: Root Mean Squared Error
    - MAE: Mean Absolute Error
    - QLIKE: Quasi-Likelihood (variance forecast metric)
    - Hit Rate: Percentage of correct directional forecasts
    """
    actual = df_forecast['actual_var'].values
    forecast = df_forecast['forecast_var'].values
    
    # Remove any NaN or infinite values
    valid = np.isfinite(actual) & np.isfinite(forecast) & (actual > 0) & (forecast > 0)
    actual = actual[valid]
    forecast = forecast[valid]
    
    # RMSE
    rmse = np.sqrt(np.mean((forecast - actual) ** 2))
    
    # MAE
    mae = np.mean(np.abs(forecast - actual))
    
    # QLIKE: -log(forecast) - actual/forecast
    qlike = np.mean(-np.log(forecast) - actual / forecast)
    
    # Relative RMSE
    rel_rmse = rmse / np.mean(actual)
    
    metrics = {
        'RMSE': rmse,
        'MAE': mae,
        'QLIKE': qlike,
        'Relative_RMSE': rel_rmse,
        'n_forecasts': len(actual)
    }
    
    return metrics


def compare_models_aic_bic(models: Dict[str, GARCHEstimatorEnhanced]) -> pd.DataFrame:
    """
    Compare models using AIC and BIC.
    
    Parameters:
    -----------
    models : Dict[model_name -> GARCHEstimatorEnhanced]
    
    Returns:
    --------
    pd.DataFrame with AIC, BIC, and rankings
    """
    results = []
    
    for name, model in models.items():
        results.append({
            'Model': name,
            'Log-Likelihood': model.log_likelihood,
            'AIC': model.aic,
            'BIC': model.bic,
            'n_params': len(model.params)
        })
    
    df = pd.DataFrame(results)
    df['AIC_rank'] = df['AIC'].rank()
    df['BIC_rank'] = df['BIC'].rank()
    df = df.sort_values('AIC')
    
    return df


# =============================================================================
# MAIN EXECUTION: ENHANCED STAGE 4
# =============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("STAGE 4 ENHANCED: GARCH WITH FULL DIAGNOSTICS")
    print("=" * 80)
    
    # Load data
    try:
        df_returns = pd.read_csv('./data/returns_demeaned.csv', index_col=0, parse_dates=True)
        df_ewma_vol = pd.read_csv('./data/ewma_volatilities.csv', index_col=0, parse_dates=True)
        print(f"\nLoaded data: {df_returns.shape}")
    except FileNotFoundError:
        raise FileNotFoundError("Run Stages 1-3 first")
    
    # Select assets for detailed analysis
    analysis_assets = ['SPY', 'QQQ', 'DIA']  # Focus on equities
    
    all_results = {}
    
    for asset in analysis_assets:
        if asset not in df_returns.columns:
            continue
        
        print(f"\n{'=' * 80}")
        print(f"ASSET: {asset}")
        print(f"{'=' * 80}")
        
        returns = df_returns[asset]
        
        # ==================================================================
        # 1. ESTIMATE STANDARD GARCH WITH STANDARD ERRORS
        # ==================================================================
        print(f"\n{'-' * 80}")
        print("1. STANDARD GARCH(1,1)")
        print(f"{'-' * 80}")
        
        garch_std = GARCHEstimatorEnhanced(model_type='standard')
        garch_std.estimate(returns, compute_std_errors=True)
        
        # ==================================================================
        # 2. ESTIMATE GJR-GARCH (FOR EQUITIES)
        # ==================================================================
        print(f"\n{'-' * 80}")
        print("2. GJR-GARCH(1,1) - ASYMMETRIC")
        print(f"{'-' * 80}")
        
        garch_gjr = GARCHEstimatorEnhanced(model_type='gjr')
        garch_gjr.estimate(returns, compute_std_errors=True)
        
        # ==================================================================
        # 3. MODEL COMPARISON (AIC/BIC)
        # ==================================================================
        print(f"\n{'-' * 80}")
        print("3. MODEL COMPARISON")
        print(f"{'-' * 80}")
        
        models = {
            'GARCH(1,1)': garch_std,
            'GJR-GARCH(1,1)': garch_gjr
        }
        
        comparison_df = compare_models_aic_bic(models)
        print("\n", comparison_df.to_string(index=False))
        
        best_model = comparison_df.iloc[0]['Model']
        print(f"\n✓ Best model by AIC: {best_model}")
        
        # ==================================================================
        # 4. NEWS IMPACT CURVES
        # ==================================================================
        print(f"\n{'-' * 80}")
        print("4. NEWS IMPACT CURVES")
        print(f"{'-' * 80}")
        
        # Standard GARCH
        fig1 = garch_std.plot_news_impact_curve()
        fig1.savefig(f'./data/{asset}_news_impact_standard.png', dpi=150, bbox_inches='tight')
        print(f"Saved: {asset}_news_impact_standard.png")
        plt.close()
        
        # GJR-GARCH
        fig2 = garch_gjr.plot_news_impact_curve()
        fig2.savefig(f'./data/{asset}_news_impact_gjr.png', dpi=150, bbox_inches='tight')
        print(f"Saved: {asset}_news_impact_gjr.png")
        plt.close()
        
        # ==================================================================
        # 5. OUT-OF-SAMPLE FORECAST EVALUATION
        # ==================================================================
        print(f"\n{'-' * 80}")
        print("5. OUT-OF-SAMPLE FORECAST EVALUATION")
        print(f"{'-' * 80}")
        
        # Standard GARCH forecast
        print("\nForecasting with Standard GARCH...")
        forecast_std = garch_std.rolling_forecast(returns, train_size=250, forecast_horizon=1)
        metrics_std = evaluate_forecasts(forecast_std)
        
        print(f"\nStandard GARCH Forecast Metrics:")
        for k, v in metrics_std.items():
            print(f"  {k}: {v:.6f}")
        
        # GJR-GARCH forecast
        print("\nForecasting with GJR-GARCH...")
        forecast_gjr = garch_gjr.rolling_forecast(returns, train_size=250, forecast_horizon=1)
        metrics_gjr = evaluate_forecasts(forecast_gjr)
        
        print(f"\nGJR-GARCH Forecast Metrics:")
        for k, v in metrics_gjr.items():
            print(f"  {k}: {v:.6f}")
        
        # Comparison
        print(f"\n{'Metric':<20} {'Standard':<15} {'GJR':<15} {'Improvement':<15}")
        print("-" * 70)
        for metric in ['RMSE', 'MAE', 'QLIKE']:
            std_val = metrics_std[metric]
            gjr_val = metrics_gjr[metric]
            improvement = ((std_val - gjr_val) / std_val) * 100
            print(f"{metric:<20} {std_val:>14.6f} {gjr_val:>14.6f} {improvement:>13.2f}%")
        
        # Store results
        all_results[asset] = {
            'standard': garch_std,
            'gjr': garch_gjr,
            'forecast_std': forecast_std,
            'forecast_gjr': forecast_gjr,
            'metrics_std': metrics_std,
            'metrics_gjr': metrics_gjr
        }
        
        # Save forecasts
        forecast_std.to_csv(f'./data/{asset}_forecast_standard.csv')
        forecast_gjr.to_csv(f'./data/{asset}_forecast_gjr.csv')
        print(f"\nSaved forecasts: {asset}_forecast_*.csv")
    
    # ==================================================================
    # FINAL SUMMARY
    # ==================================================================
    print("\n" + "=" * 80)
    print("FINAL SUMMARY: GARCH vs GJR-GARCH")
    print("=" * 80)
    
    summary_data = []
    for asset, results in all_results.items():
        summary_data.append({
            'Asset': asset,
            'Best_Model_AIC': 'GJR' if results['gjr'].aic < results['standard'].aic else 'STD',
            'GARCH_RMSE': results['metrics_std']['RMSE'],
            'GJR_RMSE': results['metrics_gjr']['RMSE'],
            'Improvement_%': ((results['metrics_std']['RMSE'] - results['metrics_gjr']['RMSE']) / 
                             results['metrics_std']['RMSE']) * 100,
            'Leverage_γ': results['gjr'].params.get('gamma', np.nan),
            'γ_tstat': (results['gjr'].params.get('gamma', np.nan) / 
                       results['gjr'].std_errors.get('gamma', np.nan))
        })
    
    summary_df = pd.DataFrame(summary_data)
    print("\n", summary_df.to_string(index=False))
    
    summary_df.to_csv('./data/garch_gjr_comparison_summary.csv', index=False)
    print("\nSaved: garch_gjr_comparison_summary.csv")
    
    print("\n" + "=" * 80)
    print("KEY FINDINGS")
    print("=" * 80)
    
    avg_improvement = summary_df['Improvement_%'].mean()
    print(f"1. Average forecast improvement (GJR vs Standard): {avg_improvement:.2f}%")
    
    significant_leverage = (summary_df['γ_tstat'].abs() > 1.96).sum()
    print(f"2. Assets with significant leverage effect: {significant_leverage}/{len(summary_df)}")
    
    print(f"3. Mean leverage coefficient (γ): {summary_df['Leverage_γ'].mean():.4f}")
    
    print("\n" + "=" * 80)
    print("STAGE 4 ENHANCED COMPLETE")
    print("=" * 80)
    print("\nOutputs saved:")
    print("  - garch_gjr_comparison_summary.csv")
    print("  - *_forecast_standard.csv")
    print("  - *_forecast_gjr.csv")
    print("  - *_news_impact_*.png")
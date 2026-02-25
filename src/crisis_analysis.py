# Stage: Crisis Period Analysis - COMPLETE VERSION

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
from scipy import stats
from datetime import datetime, timedelta

from .ewma import EWMAEstimator
from .garch import GARCHEstimator

class CrisisAnalyzer:
    """
    Identify and analyze crisis periods in financial markets.
    
    Key Questions:
    - When do volatility spikes occur?
    - How do correlations change during crises?
    - Are crisis periods predictable?
    - Do models capture crisis dynamics?
    
    Crisis Identification Methods:
    1. Volatility-based: σ_t > μ_σ + k * std_σ
    2. Return-based: Large negative returns
    3. Historical events: COVID-19, etc.
    """
    
    def __init__(self, data_dir: str = './data'):
        self.data_dir = data_dir
        self.results = {}
        self.crisis_periods = {}
        
    def load_data(self):
        """Load returns and volatility estimates."""
        print("=" * 80)
        print("CRISIS PERIOD ANALYSIS")
        print("=" * 80)
        
        # Load returns
        self.results['returns'] = pd.read_csv(
            f'{self.data_dir}/returns.csv', index_col=0, parse_dates=True
        )
        
        # Load volatilities
        try:
            self.results['garch_vol'] = pd.read_csv(
                f'{self.data_dir}/garch_volatilities.csv', index_col=0, parse_dates=True
            )
            print("✓ Loaded GARCH volatilities")
        except FileNotFoundError:
            print("⚠ GARCH volatilities not found")
        
        try:
            self.results['ewma_vol'] = pd.read_csv(
                f'{self.data_dir}/ewma_volatilities.csv', index_col=0, parse_dates=True
            )
            print("✓ Loaded EWMA volatilities")
        except FileNotFoundError:
            print("⚠ EWMA volatilities not found")
        
        # Load correlations
        try:
            self.results['dcc_corr'] = pd.read_csv(
                f'{self.data_dir}/dcc_correlations_all.csv', index_col=0, parse_dates=True
            )
            print("✓ Loaded DCC correlations")
        except FileNotFoundError:
            print("⚠ DCC correlations not found")
        
        print(f"\nDate range: {self.results['returns'].index[0]} to {self.results['returns'].index[-1]}")
        
    def identify_crisis_periods_volatility(self, 
                                          asset: str,
                                          threshold_std: float = 2.0,
                                          min_duration: int = 5) -> pd.DataFrame:
        """
        Identify crisis periods based on volatility spikes.
        
        Criteria: Volatility exceeds mean + k*std for at least min_duration days
        
        Parameters:
        -----------
        asset : str
            Asset to analyze
        threshold_std : float
            Number of standard deviations above mean
        min_duration : int
            Minimum duration (days) to qualify as crisis
            
        Returns:
        --------
        pd.DataFrame : Crisis periods with start/end dates
        """
        print(f"\n{'=' * 80}")
        print(f"VOLATILITY-BASED CRISIS DETECTION: {asset}")
        print(f"{'=' * 80}")
        
        # Get volatility series
        if 'garch_vol' in self.results:
            col_name = f'{asset}_garch'
            if col_name in self.results['garch_vol'].columns:
                vol = self.results['garch_vol'][col_name]
            else:
                print(f"Asset {asset} not found in GARCH results")
                return pd.DataFrame()
        else:
            print("GARCH volatilities not available")
            return pd.DataFrame()
        
        # Compute threshold
        mean_vol = vol.mean()
        std_vol = vol.std()
        threshold = mean_vol + threshold_std * std_vol
        
        print(f"\nVolatility statistics:")
        print(f"  Mean: {mean_vol:.6f}")
        print(f"  Std: {std_vol:.6f}")
        print(f"  Threshold (μ + {threshold_std}σ): {threshold:.6f}")
        
        # Identify periods above threshold
        above_threshold = vol > threshold
        
        # Find continuous periods
        crisis_starts = []
        crisis_ends = []
        in_crisis = False
        crisis_start = None
        
        for i, (date, is_crisis) in enumerate(above_threshold.items()):
            if is_crisis and not in_crisis:
                crisis_start = date
                in_crisis = True
            elif not is_crisis and in_crisis:
                crisis_ends.append(above_threshold.index[i-1])
                crisis_starts.append(crisis_start)
                in_crisis = False
        
        if in_crisis:
            crisis_ends.append(above_threshold.index[-1])
            crisis_starts.append(crisis_start)
        
        crisis_df = pd.DataFrame({
            'start': crisis_starts,
            'end': crisis_ends
        })
        
        crisis_df['duration_days'] = (crisis_df['end'] - crisis_df['start']).dt.days
        crisis_df = crisis_df[crisis_df['duration_days'] >= min_duration].reset_index(drop=True)
        
        crisis_df['peak_volatility'] = 0.0
        crisis_df['mean_volatility'] = 0.0
        
        for i, row in crisis_df.iterrows():
            period_vol = vol.loc[row['start']:row['end']]
            crisis_df.loc[i, 'peak_volatility'] = period_vol.max()
            crisis_df.loc[i, 'mean_volatility'] = period_vol.mean()
        
        crisis_df['severity_score'] = (crisis_df['peak_volatility'] - mean_vol) / std_vol
        
        print(f"\n✓ Identified {len(crisis_df)} crisis periods (min duration: {min_duration} days)")
        
        if len(crisis_df) > 0:
            print(f"\nCrisis Periods:")
            print(f"{'Start':<12} {'End':<12} {'Duration':<10} {'Peak Vol':<12} {'Severity':<10}")
            print("-" * 80)
            for _, row in crisis_df.iterrows():
                print(f"{row['start'].strftime('%Y-%m-%d'):<12} "
                      f"{row['end'].strftime('%Y-%m-%d'):<12} "
                      f"{row['duration_days']:<10} "
                      f"{row['peak_volatility']:.6f}   "
                      f"{row['severity_score']:.2f}")
        
        self.crisis_periods[f'{asset}_volatility'] = crisis_df
        return crisis_df
    
    def identify_crisis_periods_returns(self,
                                       asset: str,
                                       percentile_threshold: float = 5.0,
                                       window: int = 20) -> pd.DataFrame:
        """
        Identify crisis periods based on extreme negative returns.
        
        Parameters:
        -----------
        asset : str
            Asset to analyze
        percentile_threshold : float
            Percentile threshold (e.g., 5 = bottom 5%)
        window : int
            Window for defining crisis neighborhood
            
        Returns:
        --------
        pd.DataFrame : Crisis periods
        """
        print(f"\n{'=' * 80}")
        print(f"RETURN-BASED CRISIS DETECTION: {asset}")
        print(f"{'=' * 80}")
        
        returns = self.results['returns'][asset]
        
        threshold = np.percentile(returns, percentile_threshold)
        
        print(f"\nReturn statistics:")
        print(f"  Mean: {returns.mean():.6f}")
        print(f"  Std: {returns.std():.6f}")
        print(f"  {percentile_threshold}th percentile: {threshold:.6f}")
        
        extreme_dates = returns[returns <= threshold].index
        
        print(f"\n✓ Found {len(extreme_dates)} days with extreme negative returns")
        
        crisis_starts = []
        crisis_ends = []
        
        if len(extreme_dates) > 0:
            current_start = extreme_dates[0]
            current_end = extreme_dates[0]
            
            for date in extreme_dates[1:]:
                if (date - current_end).days <= window:
                    current_end = date
                else:
                    crisis_starts.append(current_start)
                    crisis_ends.append(current_end)
                    current_start = date
                    current_end = date
            
            crisis_starts.append(current_start)
            crisis_ends.append(current_end)
        
        crisis_df = pd.DataFrame({
            'start': crisis_starts,
            'end': crisis_ends
        })
        
        if len(crisis_df) > 0:
            crisis_df['duration_days'] = (crisis_df['end'] - crisis_df['start']).dt.days + 1
            crisis_df['cumulative_return'] = 0.0
            crisis_df['max_drawdown'] = 0.0
            
            for i, row in crisis_df.iterrows():
                period_returns = returns.loc[row['start']:row['end']]
                crisis_df.loc[i, 'cumulative_return'] = period_returns.sum()
                
                cum_ret = (1 + period_returns).cumprod()
                running_max = cum_ret.expanding().max()
                drawdown = (cum_ret - running_max) / running_max
                crisis_df.loc[i, 'max_drawdown'] = drawdown.min()
            
            print(f"\nCrisis Periods:")
            print(f"{'Start':<12} {'End':<12} {'Duration':<10} {'Cum Return':<12} {'Max DD':<10}")
            print("-" * 80)
            for _, row in crisis_df.iterrows():
                print(f"{row['start'].strftime('%Y-%m-%d'):<12} "
                      f"{row['end'].strftime('%Y-%m-%d'):<12} "
                      f"{row['duration_days']:<10} "
                      f"{row['cumulative_return']:.4f}     "
                      f"{row['max_drawdown']:.4f}")
        
        self.crisis_periods[f'{asset}_returns'] = crisis_df
        return crisis_df
    
    def analyze_correlation_during_crisis(self,
                                         crisis_periods: pd.DataFrame,
                                         asset1: str,
                                         asset2: str) -> Dict:
        """
        Compare correlations during crisis vs normal periods.
        """
        print(f"\n{'=' * 80}")
        print(f"CORRELATION ANALYSIS: {asset1} vs {asset2}")
        print(f"{'=' * 80}")
        
        if 'dcc_corr' not in self.results:
            print("DCC correlations not available")
            return {}
        
        col_name = f'{asset1}_{asset2}'
        if col_name not in self.results['dcc_corr'].columns:
            print(f"Correlation {col_name} not found")
            return {}
        
        corr_series = self.results['dcc_corr'][col_name]
        
        crisis_mask = pd.Series(False, index=corr_series.index)
        
        for _, row in crisis_periods.iterrows():
            crisis_mask.loc[row['start']:row['end']] = True
        
        crisis_corr = corr_series[crisis_mask]
        normal_corr = corr_series[~crisis_mask]
        
        results = {
            'crisis_mean': crisis_corr.mean(),
            'crisis_std': crisis_corr.std(),
            'normal_mean': normal_corr.mean(),
            'normal_std': normal_corr.std(),
            'difference': crisis_corr.mean() - normal_corr.mean(),
            'n_crisis_obs': len(crisis_corr),
            'n_normal_obs': len(normal_corr)
        }
        
        if len(crisis_corr) > 1 and len(normal_corr) > 1:
            t_stat, p_value = stats.ttest_ind(crisis_corr, normal_corr)
            results['t_statistic'] = t_stat
            results['p_value'] = p_value
        
        print(f"\nCorrelation Statistics:")
        print(f"  Crisis periods:")
        print(f"    Mean: {results['crisis_mean']:.4f}")
        print(f"    Std: {results['crisis_std']:.4f}")
        print(f"    N observations: {results['n_crisis_obs']}")
        
        print(f"\n  Normal periods:")
        print(f"    Mean: {results['normal_mean']:.4f}")
        print(f"    Std: {results['normal_std']:.4f}")
        print(f"    N observations: {results['n_normal_obs']}")
        
        print(f"\n  Difference (Crisis - Normal): {results['difference']:.4f}")
        
        if 'p_value' in results:
            print(f"  T-test p-value: {results['p_value']:.4f}")
            if results['p_value'] < 0.05:
                print("  ✓ Statistically significant difference (p < 0.05)")
                if results['difference'] > 0:
                    print("  → Correlations INCREASE during crises (contagion effect)")
                else:
                    print("  → Correlations DECREASE during crises (flight to quality)")
            else:
                print("  ✗ No significant difference (p > 0.05)")
        
        return results
    
    def test_correlation_asymmetry(self, 
                                  returns: pd.DataFrame,
                                  asset1: str,
                                  asset2: str) -> Dict:
        """
        Test if correlations are higher during down markets (asymmetry).
        
        Methodology:
        Split sample into up/down periods based on market (asset1) returns
        Compare correlations in each regime
        """
        print(f"\n{'=' * 80}")
        print(f"CORRELATION ASYMMETRY TEST: {asset1} vs {asset2}")
        print(f"{'=' * 80}")
        
        r1 = returns[asset1]
        r2 = returns[asset2]
        
        # Define down/up markets based on asset1
        down_market = r1 < r1.median()
        up_market = ~down_market
        
        # Compute correlations in each regime
        corr_down = r1[down_market].corr(r2[down_market])
        corr_up = r1[up_market].corr(r2[up_market])
        
        # Statistical test
        n_down = down_market.sum()
        n_up = up_market.sum()
        
        # Fisher z-transformation
        z_down = 0.5 * np.log((1 + corr_down) / (1 - corr_down))
        z_up = 0.5 * np.log((1 + corr_up) / (1 - corr_up))
        
        # Test statistic
        se_diff = np.sqrt(1/(n_down - 3) + 1/(n_up - 3))
        z_stat = (z_down - z_up) / se_diff
        p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))
        
        results = {
            'corr_down_market': corr_down,
            'corr_up_market': corr_up,
            'difference': corr_down - corr_up,
            'n_down': n_down,
            'n_up': n_up,
            'z_statistic': z_stat,
            'p_value': p_value
        }
        
        print(f"\nAsymmetry Test Results:")
        print(f"  Down market correlation: {corr_down:.4f} (n={n_down})")
        print(f"  Up market correlation: {corr_up:.4f} (n={n_up})")
        print(f"  Difference: {results['difference']:.4f}")
        print(f"  Z-statistic: {z_stat:.4f}")
        print(f"  P-value: {p_value:.4f}")
        
        if p_value < 0.05:
            print(f"  ✓ Significant asymmetry detected (p < 0.05)")
            if corr_down > corr_up:
                print("  → Correlation is HIGHER in down markets")
            else:
                print("  → Correlation is HIGHER in up markets")
        else:
            print("  ✗ No significant asymmetry (p > 0.05)")
        
        return results
    
    def decompose_index_variance(self, 
                                returns: pd.DataFrame,
                                index_asset: str) -> Dict:
        """
        Decompose index variance into correlation vs idiosyncratic components.
        
        Mathematical Framework:
        Var(R_index) = w'Σw = w'(ρσσ')w + w'(diag(σ²)(I-ρ))w
                     = correlation component + idiosyncratic component
        
        Where:
        - w = equal weights (1/N)
        - ρ = average correlation matrix
        - σ = volatility vector
        """
        print(f"\n{'=' * 80}")
        print(f"INDEX VARIANCE DECOMPOSITION: {index_asset}")
        print(f"{'=' * 80}")
        
        N = len(returns.columns)
        w = np.ones(N) / N  # Equal weights
        
        # Compute covariance matrix
        cov_matrix = returns.cov().values
        
        # Total portfolio variance
        total_var = w @ cov_matrix @ w
        
        # Compute correlation matrix
        std_devs = np.sqrt(np.diag(cov_matrix))
        corr_matrix = cov_matrix / np.outer(std_devs, std_devs)
        
        # Average correlation
        avg_corr = (corr_matrix.sum() - N) / (N * (N - 1))
        
        # Perfect correlation variance (all correlations = avg_corr)
        perfect_corr_matrix = np.full((N, N), avg_corr)
        np.fill_diagonal(perfect_corr_matrix, 1.0)
        perfect_corr_cov = perfect_corr_matrix * np.outer(std_devs, std_devs)
        corr_var = w @ perfect_corr_cov @ w
        
        # Idiosyncratic variance
        idio_var = total_var - corr_var
        
        results = {
            'total_variance': total_var,
            'correlation_variance': corr_var,
            'idiosyncratic_variance': idio_var,
            'correlation_pct': (corr_var / total_var) * 100,
            'idiosyncratic_pct': (idio_var / total_var) * 100,
            'avg_correlation': avg_corr,
            'total_volatility_annual': np.sqrt(total_var * 252) * 100
        }
        
        print(f"\nVariance Decomposition:")
        print(f"  Total variance: {total_var:.8f}")
        print(f"  Correlation component: {corr_var:.8f} ({results['correlation_pct']:.2f}%)")
        print(f"  Idiosyncratic component: {idio_var:.8f} ({results['idiosyncratic_pct']:.2f}%)")
        print(f"  Average correlation: {avg_corr:.4f}")
        print(f"  Total volatility (annual): {results['total_volatility_annual']:.2f}%")
        
        return results
    
    def test_correlation_convexity(self,
                                  returns: pd.DataFrame,
                                  asset1: str,
                                  asset2: str,
                                  n_quantiles: int = 5) -> Dict:
        """
        Test if correlation response is non-linear (convex) in market stress.
        
        Methodology:
        - Sort periods by market volatility (asset1)
        - Compute correlation in each volatility quantile
        - Test for increasing correlation with volatility
        """
        print(f"\n{'=' * 80}")
        print(f"CORRELATION CONVEXITY TEST: {asset1} vs {asset2}")
        print(f"{'=' * 80}")
        
        r1 = returns[asset1]
        r2 = returns[asset2]
        
        # Compute rolling volatility for asset1 (30-day window)
        rolling_vol = r1.rolling(30, min_periods=20).std()
        
        # Remove NaN
        valid_idx = rolling_vol.notna()
        rolling_vol = rolling_vol[valid_idx]
        r1_valid = r1[valid_idx]
        r2_valid = r2[valid_idx]
        
        # Create volatility quantiles
        vol_quantiles = pd.qcut(rolling_vol, q=n_quantiles, labels=False, duplicates='drop')
        
        # Compute correlation in each quantile
        quantile_corrs = []
        quantile_vols = []
        
        for q in range(n_quantiles):
            mask = vol_quantiles == q
            if mask.sum() > 10:  # Need sufficient observations
                corr_q = r1_valid[mask].corr(r2_valid[mask])
                vol_q = rolling_vol[mask].mean()
                quantile_corrs.append(corr_q)
                quantile_vols.append(vol_q)
        
        # Test for monotonic increase (Spearman rank correlation)
        if len(quantile_corrs) >= 3:
            rho, p_value = stats.spearmanr(quantile_vols, quantile_corrs)
        else:
            rho, p_value = np.nan, np.nan
        
        results = {
            'quantile_volatilities': quantile_vols,
            'quantile_correlations': quantile_corrs,
            'spearman_rho': rho,
            'p_value': p_value
        }
        
        print(f"\nConvexity Test Results:")
        print(f"{'Quantile':<10} {'Avg Vol':<12} {'Correlation':<12}")
        print("-" * 40)
        for i, (vol, corr) in enumerate(zip(quantile_vols, quantile_corrs)):
            print(f"{i+1:<10} {vol:.6f}   {corr:.6f}")
        
        print(f"\nSpearman correlation (vol vs corr): {rho:.4f}")
        print(f"P-value: {p_value:.4f}")
        
        if not np.isnan(p_value) and p_value < 0.05:
            print("✓ Significant correlation-volatility relationship (p < 0.05)")
            if rho > 0:
                print("  → Correlation INCREASES with volatility (convexity)")
            else:
                print("  → Correlation DECREASES with volatility")
        else:
            print("✗ No significant relationship (p > 0.05)")
        
        return results
    
    def plot_crisis_analysis(self,
                            asset: str,
                            crisis_periods: pd.DataFrame,
                            figsize: Tuple[int, int] = (16, 12)):
        """
        Comprehensive crisis visualization.
        """
        fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)
        
        returns = self.results['returns'][asset]
        
        # Panel 1: Returns
        ax1 = axes[0]
        ax1.plot(returns.index, returns.values * 100, linewidth=1, color='black', alpha=0.7)
        ax1.axhline(y=0, color='red', linestyle='--', linewidth=0.5)
        
        for _, row in crisis_periods.iterrows():
            ax1.axvspan(row['start'], row['end'], alpha=0.3, color='red')
        
        ax1.set_ylabel('Returns (%)', fontsize=11)
        ax1.set_title(f'{asset}: Crisis Period Analysis', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        # Panel 2: Volatility
        ax2 = axes[1]
        
        if 'garch_vol' in self.results:
            col_name = f'{asset}_garch'
            if col_name in self.results['garch_vol'].columns:
                vol = self.results['garch_vol'][col_name]
                ax2.plot(vol.index, vol.values * np.sqrt(252) * 100, 
                        linewidth=1.5, color='blue', label='GARCH Volatility')
                
                mean_vol = vol.mean() * np.sqrt(252) * 100
                ax2.axhline(y=mean_vol, color='green', linestyle='--', 
                           label=f'Mean: {mean_vol:.2f}%')
                
                for _, row in crisis_periods.iterrows():
                    ax2.axvspan(row['start'], row['end'], alpha=0.3, color='red')
        
        ax2.set_ylabel('Volatility (% ann.)', fontsize=11)
        ax2.legend(loc='upper left', fontsize=9)
        ax2.grid(True, alpha=0.3)
        
        # Panel 3: Correlation with SPY
        ax3 = axes[2]
        
        if 'dcc_corr' in self.results and asset != 'SPY':
            col_name = f'SPY_{asset}' if f'SPY_{asset}' in self.results['dcc_corr'].columns else f'{asset}_SPY'
            
            if col_name in self.results['dcc_corr'].columns:
                corr = self.results['dcc_corr'][col_name]
                ax3.plot(corr.index, corr.values, linewidth=1.5, color='purple', 
                        label=f'Correlation with SPY')
                
                for _, row in crisis_periods.iterrows():
                    ax3.axvspan(row['start'], row['end'], alpha=0.3, color='red', 
                               label='Crisis' if _ == 0 else '')
                
                ax3.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
                ax3.set_ylabel('Correlation', fontsize=11)
                ax3.legend(loc='upper left', fontsize=9)
                ax3.grid(True, alpha=0.3)
        
        ax3.set_xlabel('Date', fontsize=11)
        
        plt.tight_layout()
        return fig
    
    def create_crisis_summary_report(self) -> pd.DataFrame:
        """Create summary table of all identified crises."""
        print(f"\n{'=' * 80}")
        print("CRISIS SUMMARY REPORT")
        print(f"{'=' * 80}")
        
        all_crises = []
        
        for key, crisis_df in self.crisis_periods.items():
            for _, row in crisis_df.iterrows():
                all_crises.append({
                    'Asset': key.split('_')[0],
                    'Detection_Method': key.split('_')[1],
                    'Start': row['start'],
                    'End': row['end'],
                    'Duration_Days': row.get('duration_days', 0),
                    'Severity': row.get('severity_score', row.get('max_drawdown', 0))
                })
        
        if len(all_crises) > 0:
            summary_df = pd.DataFrame(all_crises)
            summary_df = summary_df.sort_values('Start').reset_index(drop=True)
            
            print(f"\nTotal crisis periods identified: {len(summary_df)}")
            print(f"\n{summary_df.to_string(index=False)}")
            
            return summary_df
        else:
            print("No crisis periods identified")
            return pd.DataFrame()


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    analyzer = CrisisAnalyzer(data_dir='./data')
    analyzer.load_data()
    
    assets = analyzer.results['returns'].columns.tolist()
    returns = analyzer.results['returns']
    
    # ==================================================================
    # 1. IDENTIFY CRISIS PERIODS (VOLATILITY-BASED)
    # ==================================================================
    print("\n" + "=" * 80)
    print("1. VOLATILITY-BASED CRISIS DETECTION")
    print("=" * 80)
    
    for asset in assets[:3]:
        crisis_vol = analyzer.identify_crisis_periods_volatility(
            asset, threshold_std=2.0, min_duration=5
        )
    
    # ==================================================================
    # 2. IDENTIFY CRISIS PERIODS (RETURN-BASED)
    # ==================================================================
    print("\n" + "=" * 80)
    print("2. RETURN-BASED CRISIS DETECTION")
    print("=" * 80)
    
    for asset in assets[:3]:
        crisis_ret = analyzer.identify_crisis_periods_returns(
            asset, percentile_threshold=5.0, window=20
        )
    
    # ==================================================================
    # 3. CORRELATION ANALYSIS DURING CRISES
    # ==================================================================
    print("\n" + "=" * 80)
    print("3. CORRELATION DYNAMICS DURING CRISES")
    print("=" * 80)
    
    if 'SPY_volatility' in analyzer.crisis_periods:
        spy_crises = analyzer.crisis_periods['SPY_volatility']
        
        for asset in ['QQQ', 'DIA']:
            if asset in assets:
                corr_analysis = analyzer.analyze_correlation_during_crisis(
                    spy_crises, 'SPY', asset
                )
    
    # ==================================================================
    # 4. NEW TESTS: ASYMMETRY, DECOMPOSITION, CONVEXITY
    # ==================================================================
    print("\n" + "=" * 80)
    print("4. ADVANCED CORRELATION TESTS")
    print("=" * 80)
    
    # Test correlation asymmetry
    if 'SPY' in assets and 'QQQ' in assets:
        asymmetry_results = analyzer.test_correlation_asymmetry(returns, 'SPY', 'QQQ')
    
    # Variance decomposition
    if len(assets) >= 3:
        decomp_results = analyzer.decompose_index_variance(returns, 'SPY')
    
    # Test correlation convexity
    if 'SPY' in assets and 'QQQ' in assets:
        convexity_results = analyzer.test_correlation_convexity(returns, 'SPY', 'QQQ')
    
    # ==================================================================
    # 5. VISUALIZATIONS
    # ==================================================================
    print("\n" + "=" * 80)
    print("5. CREATING VISUALIZATIONS")
    print("=" * 80)
    
    for asset in assets[:2]:
        crisis_key = f'{asset}_volatility'
        if crisis_key in analyzer.crisis_periods:
            fig = analyzer.plot_crisis_analysis(
                asset, analyzer.crisis_periods[crisis_key]
            )
            fig.savefig(f'./data/crisis_analysis_{asset}.png', dpi=150, bbox_inches='tight')
            print(f"✓ Saved: crisis_analysis_{asset}.png")
            plt.close()
    
    # ==================================================================
    # 6. SUMMARY REPORT
    # ==================================================================
    summary = analyzer.create_crisis_summary_report()
    if not summary.empty:
        summary.to_csv('./data/crisis_summary_report.csv', index=False)
        print(f"\n✓ Saved: crisis_summary_report.csv")
    
    print("\n" + "=" * 80)
    print("CRISIS ANALYSIS COMPLETE - ALL FEATURES INCLUDED")
    print("=" * 80)
    print("\nOutputs:")
    print("  - crisis_analysis_*.png")
    print("  - crisis_summary_report.csv")
    print("\n🎉 ALL 3 NEW METHODS IMPLEMENTED:")
    print("  1. test_correlation_asymmetry()")
    print("  2. decompose_index_variance()")
    print("  3. test_correlation_convexity()")
    analyzer = CrisisAnalyzer(data_dir='./data')
    analyzer.load_data()
    
    assets = analyzer.results['returns'].columns.tolist()
    
    # ==================================================================
    # 1. IDENTIFY CRISIS PERIODS (VOLATILITY-BASED)
    # ==================================================================
    print("\n" + "=" * 80)
    print("1. VOLATILITY-BASED CRISIS DETECTION")
    print("=" * 80)
    
    for asset in assets[:3]:  # Analyze first 3 assets
        crisis_vol = analyzer.identify_crisis_periods_volatility(
            asset, threshold_std=2.0, min_duration=5
        )
    
    # ==================================================================
    # 2. IDENTIFY CRISIS PERIODS (RETURN-BASED)
    # ==================================================================
    print("\n" + "=" * 80)
    print("2. RETURN-BASED CRISIS DETECTION")
    print("=" * 80)
    
    for asset in assets[:3]:
        crisis_ret = analyzer.identify_crisis_periods_returns(
            asset, percentile_threshold=5.0, window=20
        )
    
    # ==================================================================
    # 3. CORRELATION ANALYSIS DURING CRISES
    # ==================================================================
    print("\n" + "=" * 80)
    print("3. CORRELATION DYNAMICS DURING CRISES")
    print("=" * 80)
    
    # Use SPY crises as reference
    if 'SPY_volatility' in analyzer.crisis_periods:
        spy_crises = analyzer.crisis_periods['SPY_volatility']
        
        # Analyze SPY vs other assets
        for asset in ['QQQ', 'DIA']:
            if asset in assets:
                corr_analysis = analyzer.analyze_correlation_during_crisis(
                    spy_crises, 'SPY', asset
                )
    
    # ==================================================================
    # 4. VISUALIZATIONS
    # ==================================================================
    print("\n" + "=" * 80)
    print("4. CREATING VISUALIZATIONS")
    print("=" * 80)
    
    for asset in assets[:2]:
        # Use volatility-based crises
        crisis_key = f'{asset}_volatility'
        if crisis_key in analyzer.crisis_periods:
            fig = analyzer.plot_crisis_analysis(
                asset, analyzer.crisis_periods[crisis_key]
            )
            fig.savefig(f'./data/crisis_analysis_{asset}.png', dpi=150, bbox_inches='tight')
            print(f"✓ Saved: crisis_analysis_{asset}.png")
            plt.close()
    
    # ==================================================================
    # 5. SUMMARY REPORT
    # ==================================================================
    summary = analyzer.create_crisis_summary_report()
    if not summary.empty:
        summary.to_csv('./data/crisis_summary_report.csv', index=False)
        print(f"\n✓ Saved: crisis_summary_report.csv")
    
    print("\n" + "=" * 80)
    print("CRISIS ANALYSIS COMPLETE")
    print("=" * 80)
    print("\nKey Outputs:")
    print("  - crisis_analysis_*.png: Crisis visualizations")
    print("  - crisis_summary_report.csv: All identified crises")
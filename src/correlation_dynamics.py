# Stage: Correlation Dynamics Analysis

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple
from scipy import stats

from .ewma import EWMAEstimator

class CorrelationDynamicsAnalyzer:
    """
    Analyze time-varying correlations between assets using:
    1. Rolling window correlations
    2. EWMA correlations (from Stage 3)
    3. DCC-GARCH correlations (from Stage 5)
    
    Key Questions:
    - How stable are correlations over time?
    - Do correlations increase during crisis periods?
    - Which model captures correlation dynamics best?
    """
    
    def __init__(self, data_dir: str = './data'):
        self.data_dir = data_dir
        self.results = {}
        
    def load_data(self):
        """Load returns and correlation estimates."""
        print("=" * 80)
        print("CORRELATION DYNAMICS ANALYSIS")
        print("=" * 80)
        
        # Load returns
        self.results['returns'] = pd.read_csv(
            f'{self.data_dir}/returns.csv', index_col=0, parse_dates=True
        )
        
        # Load EWMA correlations
        try:
            self.results['ewma_corr'] = pd.read_csv(
                f'{self.data_dir}/ewma_correlation_latest.csv', index_col=0
            )
            print("✓ Loaded EWMA correlations")
        except FileNotFoundError:
            print("⚠ EWMA correlations not found")
        
        # Load DCC correlations
        try:
            self.results['dcc_corr'] = pd.read_csv(
                f'{self.data_dir}/dcc_correlations_all.csv', index_col=0, parse_dates=True
            )
            print("✓ Loaded DCC correlations")
        except FileNotFoundError:
            print("⚠ DCC correlations not found")
        
        print(f"\nAssets: {', '.join(self.results['returns'].columns)}")
        
    def compute_rolling_correlations(self, 
                                     window: int = 60,
                                     min_periods: int = 30) -> pd.DataFrame:
        """
        Compute rolling window correlations.
        
        Parameters:
        -----------
        window : int
            Rolling window size (trading days)
        min_periods : int
            Minimum observations required
        
        Returns:
        --------
        pd.DataFrame : Rolling correlations for all pairs
        """
        print(f"\n{'=' * 80}")
        print(f"ROLLING CORRELATIONS (window={window} days)")
        print(f"{'=' * 80}")
        
        returns = self.results['returns']
        assets = returns.columns.tolist()
        N = len(assets)
        
        rolling_corrs = {}
        
        for i in range(N):
            for j in range(i+1, N):
                asset1, asset2 = assets[i], assets[j]
                
                # Compute rolling correlation
                corr_series = returns[asset1].rolling(window, min_periods=min_periods).corr(returns[asset2])
                
                rolling_corrs[f'{asset1}_{asset2}'] = corr_series
                
                print(f"{asset1} vs {asset2}:")
                print(f"  Mean: {corr_series.mean():.4f}")
                print(f"  Std: {corr_series.std():.4f}")
                print(f"  Range: [{corr_series.min():.4f}, {corr_series.max():.4f}]")
        
        df_rolling = pd.DataFrame(rolling_corrs)
        df_rolling.to_csv(f'{self.data_dir}/rolling_correlations.csv')
        print(f"\n✓ Saved: rolling_correlations.csv")
        
        return df_rolling
    
    def analyze_correlation_stability(self, rolling_corrs: pd.DataFrame) -> Dict:
        """
        Analyze correlation stability over time.
        
        Metrics:
        - Time-variation (std of correlation)
        - Regime shifts (breakpoint tests)
        - Crisis correlation (compare high/low volatility periods)
        """
        print(f"\n{'=' * 80}")
        print("CORRELATION STABILITY ANALYSIS")
        print(f"{'=' * 80}")
        
        stability_metrics = {}
        
        for col in rolling_corrs.columns:
            corr_series = rolling_corrs[col].dropna()
            
            # Coefficient of variation
            cv = corr_series.std() / abs(corr_series.mean()) if corr_series.mean() != 0 else np.inf
            
            # Count regime shifts (large changes)
            diff = corr_series.diff().abs()
            large_shifts = (diff > diff.quantile(0.95)).sum()
            
            # Autocorrelation (persistence)
            acf = corr_series.autocorr(lag=1)
            
            stability_metrics[col] = {
                'mean': corr_series.mean(),
                'std': corr_series.std(),
                'cv': cv,
                'min': corr_series.min(),
                'max': corr_series.max(),
                'range': corr_series.max() - corr_series.min(),
                'large_shifts': large_shifts,
                'persistence_acf1': acf
            }
        
        # Print summary
        print(f"\n{'Pair':<20} {'Mean':<8} {'Std':<8} {'Range':<8} {'Shifts':<8} {'Persist':<8}")
        print("-" * 80)
        for pair, metrics in stability_metrics.items():
            print(f"{pair:<20} {metrics['mean']:>7.4f} {metrics['std']:>7.4f} "
                  f"{metrics['range']:>7.4f} {metrics['large_shifts']:>7} {metrics['persistence_acf1']:>7.4f}")
        
        # Save
        pd.DataFrame(stability_metrics).T.to_csv(f'{self.data_dir}/correlation_stability.csv')
        print(f"\n✓ Saved: correlation_stability.csv")
        
        return stability_metrics
    
    def compare_correlation_models(self, asset1: str, asset2: str) -> Dict:
        """
        Compare correlation estimates across models.
        
        Models:
        1. Rolling window (60-day)
        2. EWMA
        3. DCC-GARCH
        """
        print(f"\n{'=' * 80}")
        print(f"MODEL COMPARISON: {asset1} vs {asset2}")
        print(f"{'=' * 80}")
        
        comparison = {}
        
        # Rolling correlation
        returns = self.results['returns']
        rolling = returns[asset1].rolling(60, min_periods=30).corr(returns[asset2])
        comparison['Rolling'] = {
            'mean': rolling.mean(),
            'std': rolling.std(),
            'latest': rolling.iloc[-1]
        }
        
        # EWMA correlation
        if 'ewma_corr' in self.results:
            if asset1 in self.results['ewma_corr'].index and asset2 in self.results['ewma_corr'].columns:
                ewma_corr = self.results['ewma_corr'].loc[asset1, asset2]
                comparison['EWMA'] = {
                    'mean': ewma_corr,
                    'std': np.nan,
                    'latest': ewma_corr
                }
        
        # DCC correlation
        if 'dcc_corr' in self.results:
            col_name = f'{asset1}_{asset2}'
            if col_name in self.results['dcc_corr'].columns:
                dcc_series = self.results['dcc_corr'][col_name]
                comparison['DCC'] = {
                    'mean': dcc_series.mean(),
                    'std': dcc_series.std(),
                    'latest': dcc_series.iloc[-1]
                }
        
        # Print comparison
        print(f"\n{'Model':<15} {'Mean':<10} {'Std':<10} {'Latest':<10}")
        print("-" * 50)
        for model, stats in comparison.items():
            print(f"{model:<15} {stats['mean']:>9.4f} {stats['std']:>9.4f} {stats['latest']:>9.4f}")
        
        return comparison
    
    def plot_correlation_dynamics_comparison(self, 
                                            asset1: str, 
                                            asset2: str,
                                            figsize: Tuple[int, int] = (15, 10)):
        """
        Plot correlation dynamics across all models.
        """
        fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)
        
        returns = self.results['returns']
        
        # Panel 1: Rolling correlation
        ax1 = axes[0]
        rolling = returns[asset1].rolling(60, min_periods=30).corr(returns[asset2])
        ax1.plot(rolling.index, rolling.values, linewidth=2, label='Rolling (60d)', color='blue')
        ax1.axhline(y=rolling.mean(), color='red', linestyle='--', label=f'Mean: {rolling.mean():.3f}')
        ax1.set_ylabel('Correlation')
        ax1.set_title('Rolling Window Correlation', fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Panel 2: DCC correlation
        ax2 = axes[1]
        if 'dcc_corr' in self.results:
            col_name = f'{asset1}_{asset2}'
            if col_name in self.results['dcc_corr'].columns:
                dcc_series = self.results['dcc_corr'][col_name]
                ax2.plot(dcc_series.index, dcc_series.values, linewidth=2, label='DCC-GARCH', color='green')
                ax2.axhline(y=dcc_series.mean(), color='red', linestyle='--', label=f'Mean: {dcc_series.mean():.3f}')
                ax2.set_ylabel('Correlation')
                ax2.set_title('DCC-GARCH Correlation', fontweight='bold')
                ax2.legend()
                ax2.grid(True, alpha=0.3)
        
        # Panel 3: Comparison overlay
        ax3 = axes[2]
        ax3.plot(rolling.index, rolling.values, linewidth=1.5, label='Rolling', alpha=0.7, color='blue')
        
        if 'dcc_corr' in self.results:
            col_name = f'{asset1}_{asset2}'
            if col_name in self.results['dcc_corr'].columns:
                dcc_series = self.results['dcc_corr'][col_name]
                ax3.plot(dcc_series.index, dcc_series.values, linewidth=1.5, label='DCC', alpha=0.7, color='green')
        
        if 'ewma_corr' in self.results:
            if asset1 in self.results['ewma_corr'].index:
                ewma_val = self.results['ewma_corr'].loc[asset1, asset2]
                ax3.axhline(y=ewma_val, color='purple', linestyle=':', linewidth=2, label=f'EWMA: {ewma_val:.3f}')
        
        ax3.set_xlabel('Date')
        ax3.set_ylabel('Correlation')
        ax3.set_title('Model Comparison', fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        plt.suptitle(f'Correlation Dynamics: {asset1} vs {asset2}', 
                    fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout()
        
        return fig
    
    def create_correlation_heatmap_over_time(self, 
                                            dates: List[str] = None,
                                            figsize: Tuple[int, int] = (18, 6)):
        """
        Create correlation heatmap snapshots at different time points.
        """
        if 'dcc_corr' not in self.results:
            print("⚠ DCC correlations not available")
            return None
        
        returns = self.results['returns']
        assets = returns.columns.tolist()
        N = len(assets)
        
        # Select dates (start, middle, end)
        if dates is None:
            idx_start = len(returns) // 4
            idx_mid = len(returns) // 2
            idx_end = -1
            dates_idx = [idx_start, idx_mid, idx_end]
            date_labels = ['Early Period', 'Mid Period', 'Latest']
        
        fig, axes = plt.subplots(1, 3, figsize=figsize)
        
        for ax, idx, label in zip(axes, dates_idx, date_labels):
            # Reconstruct correlation matrix from DCC
            corr_matrix = np.eye(N)
            
            for i in range(N):
                for j in range(i+1, N):
                    col_name = f'{assets[i]}_{assets[j]}'
                    if col_name in self.results['dcc_corr'].columns:
                        corr_val = self.results['dcc_corr'][col_name].iloc[idx]
                        corr_matrix[i, j] = corr_val
                        corr_matrix[j, i] = corr_val
            
            sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='RdBu_r',
                       center=0, vmin=-1, vmax=1, square=True, ax=ax,
                       xticklabels=assets, yticklabels=assets,
                       cbar_kws={'label': 'Correlation'})
            
            date_str = returns.index[idx].strftime('%Y-%m-%d')
            ax.set_title(f'{label}\n{date_str}', fontweight='bold')
        
        plt.suptitle('Correlation Matrix Evolution (DCC-GARCH)', 
                    fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        return fig


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    analyzer = CorrelationDynamicsAnalyzer(data_dir='./data')
    analyzer.load_data()
    
    # 1. Compute rolling correlations
    rolling_corrs = analyzer.compute_rolling_correlations(window=60)
    
    # 2. Analyze stability
    stability = analyzer.analyze_correlation_stability(rolling_corrs)
    
    # 3. Model comparison for key pairs
    assets = analyzer.results['returns'].columns.tolist()
    pairs = [(assets[0], assets[1]), (assets[0], assets[2])]
    
    for asset1, asset2 in pairs:
        # Compare models
        comparison = analyzer.compare_correlation_models(asset1, asset2)
        
        # Plot dynamics
        fig = analyzer.plot_correlation_dynamics_comparison(asset1, asset2)
        fig.savefig(f'./data/correlation_dynamics_{asset1}_{asset2}.png', 
                   dpi=150, bbox_inches='tight')
        print(f"✓ Saved: correlation_dynamics_{asset1}_{asset2}.png")
        plt.close()
    
    # 4. Create correlation evolution heatmap
    fig = analyzer.create_correlation_heatmap_over_time()
    if fig is not None:
        fig.savefig('./data/correlation_heatmap_evolution.png', dpi=150, bbox_inches='tight')
        print("✓ Saved: correlation_heatmap_evolution.png")
        plt.close()
    
    print("\n" + "=" * 80)
    print("CORRELATION DYNAMICS ANALYSIS COMPLETE")
    print("=" * 80)
    print("\nKey Findings:")
    print("1. Correlation stability measured across time")
    print("2. Model comparisons (Rolling, EWMA, DCC)")
    print("3. Visualization of correlation evolution")
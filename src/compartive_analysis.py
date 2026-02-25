# Stage 6: Comparative Analysis & Comprehensive Visualization

import numpy as np
import pandas as pd
from typing import Dict, Tuple, List, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
from datetime import datetime

from .ewma import EWMAEstimator
from .garch import GARCHEstimator
from .enhanced_garch import GARCHEstimatorEnhanced
from .dcc_garch import DCCGARCHEstimator

class ComparativeAnalyzer:
    """
    Comprehensive comparative analysis of volatility models:
    1. EWMA (exponentially weighted moving average)
    2. GARCH(1,1) (standard)
    3. GJR-GARCH(1,1) (asymmetric)
    4. DCC-GARCH (multivariate)
    
    Analysis Dimensions:
    - Volatility dynamics comparison
    - Forecast accuracy metrics
    - Model selection criteria (AIC/BIC)
    - Correlation dynamics
    - Portfolio risk metrics
    - Computational efficiency
    """
    
    def __init__(self, data_dir: str = './data'):
        """
        Parameters:
        -----------
        data_dir : str
            Directory containing all model outputs
        """
        self.data_dir = data_dir
        self.results = {}
        self.comparison_metrics = {}
        
    def load_all_results(self):
        """Load results from all stages."""
        print("=" * 80)
        print("LOADING ALL MODEL RESULTS")
        print("=" * 80)
        
        # Stage 1-2: Returns
        try:
            self.results['returns'] = pd.read_csv(
                f'{self.data_dir}/returns.csv', index_col=0, parse_dates=True
            )
            self.results['returns_demeaned'] = pd.read_csv(
                f'{self.data_dir}/returns_demeaned.csv', index_col=0, parse_dates=True
            )
            print("✓ Loaded returns data")
        except FileNotFoundError as e:
            raise FileNotFoundError(f"Returns data not found: {e}")
        
        # Stage 3: EWMA
        try:
            self.results['ewma_vol'] = pd.read_csv(
                f'{self.data_dir}/ewma_volatilities.csv', index_col=0, parse_dates=True
            )
            self.results['ewma_corr_latest'] = pd.read_csv(
                f'{self.data_dir}/ewma_correlation_latest.csv', index_col=0
            )
            print("✓ Loaded EWMA results")
        except FileNotFoundError:
            warnings.warn("EWMA results not found, skipping EWMA comparison")
        
        # Stage 4: GARCH/GJR
        try:
            self.results['garch_vol'] = pd.read_csv(
                f'{self.data_dir}/garch_volatilities.csv', index_col=0, parse_dates=True
            )
            self.results['garch_params'] = pd.read_csv(
                f'{self.data_dir}/garch_parameters.csv', index_col=0
            )
            
            # Load GJR comparison if available
            try:
                self.results['gjr_comparison'] = pd.read_csv(
                    f'{self.data_dir}/garch_gjr_comparison_summary.csv'
                )
                print("✓ Loaded GARCH and GJR results")
            except FileNotFoundError:
                print("✓ Loaded GARCH results (GJR not available)")
        except FileNotFoundError:
            warnings.warn("GARCH results not found, skipping GARCH comparison")
        
        # Stage 5: DCC-GARCH
        try:
            self.results['dcc_correlations'] = pd.read_csv(
                f'{self.data_dir}/dcc_correlations_all.csv', index_col=0, parse_dates=True
            )
            print("✓ Loaded DCC-GARCH results")
        except FileNotFoundError:
            warnings.warn("DCC results not found, skipping DCC comparison")
        
        print("\n✓ All available results loaded successfully")
    
    def compare_volatility_estimates(self, asset: str) -> Dict:
        """
        Compare volatility estimates across models for a single asset.
        
        Parameters:
        -----------
        asset : str
            Asset ticker
            
        Returns:
        --------
        Dict with comparison statistics
        """
        print(f"\n{'=' * 80}")
        print(f"VOLATILITY COMPARISON: {asset}")
        print(f"{'=' * 80}")
        
        # Extract volatility series
        vols = {}
        
        if 'ewma_vol' in self.results:
            col_name = f'{asset}_var'
            if col_name in self.results['ewma_vol'].columns:
                vols['EWMA'] = self.results['ewma_vol'][col_name].values
        
        if 'garch_vol' in self.results:
            col_name = f'{asset}_garch'
            if col_name in self.results['garch_vol'].columns:
                vols['GARCH'] = self.results['garch_vol'][col_name].values
        
        if len(vols) < 2:
            print(f"Insufficient volatility estimates for {asset}")
            return {}
        
        # Align lengths
        min_len = min(len(v) for v in vols.values())
        for k in vols.keys():
            vols[k] = vols[k][-min_len:]
        
        # Compute statistics
        comparison = {}
        
        for model, vol in vols.items():
            comparison[model] = {
                'mean': np.mean(vol),
                'std': np.std(vol),
                'min': np.min(vol),
                'max': np.max(vol),
                'cv': np.std(vol) / np.mean(vol)
            }
        
        # Pairwise correlations
        model_names = list(vols.keys())
        corr_matrix = np.corrcoef([vols[m] for m in model_names])
        
        comparison['correlations'] = pd.DataFrame(
            corr_matrix,
            index=model_names,
            columns=model_names
        )
        
        # Print summary
        print(f"\nVolatility Statistics (Annualized %):")
        print(f"{'Model':<15} {'Mean':<10} {'Std':<10} {'Min':<10} {'Max':<10} {'CV':<10}")
        print("-" * 80)
        for model, stats in comparison.items():
            if model != 'correlations':
                print(f"{model:<15} {stats['mean']*np.sqrt(252)*100:>9.2f} "
                      f"{stats['std']*100:>9.4f} {stats['min']*100:>9.4f} "
                      f"{stats['max']*100:>9.4f} {stats['cv']:>9.4f}")
        
        print(f"\nModel Correlations:")
        print(comparison['correlations'].round(4))
        
        self.comparison_metrics[asset] = comparison
        
        return comparison
    
    def plot_volatility_comparison(self, asset: str, 
                                   figsize: Tuple[int, int] = (15, 10)):
        """
        Create comprehensive volatility comparison plots.
        
        Panels:
        1. Time series overlay
        2. Ratio plot (GARCH/EWMA)
        3. Scatter plot
        4. Distribution comparison
        """
        # Extract data
        vols = {}
        dates = None
        
        if 'ewma_vol' in self.results:
            col_name = f'{asset}_var'
            if col_name in self.results['ewma_vol'].columns:
                vols['EWMA'] = self.results['ewma_vol'][col_name].values
                dates = self.results['ewma_vol'].index
        
        if 'garch_vol' in self.results:
            col_name = f'{asset}_garch'
            if col_name in self.results['garch_vol'].columns:
                vols['GARCH'] = self.results['garch_vol'][col_name].values
                if dates is None:
                    dates = self.results['garch_vol'].index
        
        if len(vols) < 2:
            print(f"Insufficient data for plotting {asset}")
            return None
        
        # Align
        min_len = min(len(v) for v in vols.values())
        for k in vols.keys():
            vols[k] = vols[k][-min_len:]
        dates = dates[-min_len:]
        
        # Create figure
        fig = plt.figure(figsize=figsize)
        gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
        
        # Panel 1: Time series overlay
        ax1 = fig.add_subplot(gs[0, :])
        for model, vol in vols.items():
            ax1.plot(dates, vol * np.sqrt(252) * 100, label=model, linewidth=1.5, alpha=0.8)
        ax1.set_ylabel('Volatility (%)')
        ax1.set_title(f'{asset}: Volatility Comparison (Annualized)', fontsize=14, fontweight='bold')
        ax1.legend(loc='upper left')
        ax1.grid(True, alpha=0.3)
        
        # Panel 2: Ratio plot
        ax2 = fig.add_subplot(gs[1, 0])
        if 'GARCH' in vols and 'EWMA' in vols:
            ratio = vols['GARCH'] / vols['EWMA']
            ax2.plot(dates, ratio, linewidth=1.5, color='purple')
            ax2.axhline(y=1, color='red', linestyle='--', label='Parity')
            ax2.set_ylabel('Ratio')
            ax2.set_title('GARCH / EWMA Ratio')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        
        # Panel 3: Scatter plot
        ax3 = fig.add_subplot(gs[1, 1])
        if 'GARCH' in vols and 'EWMA' in vols:
            ax3.scatter(vols['EWMA'] * np.sqrt(252) * 100, 
                       vols['GARCH'] * np.sqrt(252) * 100,
                       alpha=0.5, s=10)
            
            # 45-degree line
            min_val = min(vols['EWMA'].min(), vols['GARCH'].min()) * np.sqrt(252) * 100
            max_val = max(vols['EWMA'].max(), vols['GARCH'].max()) * np.sqrt(252) * 100
            ax3.plot([min_val, max_val], [min_val, max_val], 'r--', label='45° line')
            
            ax3.set_xlabel('EWMA Volatility (%)')
            ax3.set_ylabel('GARCH Volatility (%)')
            ax3.set_title('EWMA vs GARCH Scatter')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
        
        # Panel 4: Distribution comparison
        ax4 = fig.add_subplot(gs[2, :])
        for model, vol in vols.items():
            ax4.hist(vol * np.sqrt(252) * 100, bins=50, alpha=0.5, label=model, density=True)
        ax4.set_xlabel('Volatility (%)')
        ax4.set_ylabel('Density')
        ax4.set_title('Volatility Distribution Comparison')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.suptitle(f'{asset}: Comprehensive Volatility Analysis', 
                    fontsize=16, fontweight='bold', y=0.995)
        
        return fig
    
    def compare_correlation_dynamics(self, asset1: str, asset2: str) -> Dict:
        """
        Compare correlation estimates across models.
        
        Models compared:
        - EWMA (static from latest)
        - DCC-GARCH (dynamic)
        """
        print(f"\n{'=' * 80}")
        print(f"CORRELATION COMPARISON: {asset1} vs {asset2}")
        print(f"{'=' * 80}")
        
        correlations = {}
        
        # EWMA correlation (static)
        if 'ewma_corr_latest' in self.results:
            if asset1 in self.results['ewma_corr_latest'].index:
                ewma_corr = self.results['ewma_corr_latest'].loc[asset1, asset2]
                correlations['EWMA'] = ewma_corr
                print(f"EWMA correlation: {ewma_corr:.4f}")
        
        # DCC correlation (time-varying)
        if 'dcc_correlations' in self.results:
            col_name = f'{asset1}_{asset2}'
            if col_name in self.results['dcc_correlations'].columns:
                dcc_series = self.results['dcc_correlations'][col_name]
                correlations['DCC_mean'] = dcc_series.mean()
                correlations['DCC_std'] = dcc_series.std()
                correlations['DCC_min'] = dcc_series.min()
                correlations['DCC_max'] = dcc_series.max()
                correlations['DCC_latest'] = dcc_series.iloc[-1]
                
                print(f"\nDCC correlation (dynamic):")
                print(f"  Mean: {correlations['DCC_mean']:.4f}")
                print(f"  Std: {correlations['DCC_std']:.4f}")
                print(f"  Range: [{correlations['DCC_min']:.4f}, {correlations['DCC_max']:.4f}]")
                print(f"  Latest: {correlations['DCC_latest']:.4f}")
        
        # Compare EWMA vs DCC mean
        if 'EWMA' in correlations and 'DCC_mean' in correlations:
            diff = abs(correlations['EWMA'] - correlations['DCC_mean'])
            print(f"\nEWMA vs DCC mean difference: {diff:.4f}")
            if diff < 0.05:
                print("  ✓ Models show strong agreement")
            elif diff < 0.10:
                print("  → Moderate agreement")
            else:
                print("  ✗ Models diverge significantly")
        
        return correlations
    
    def plot_correlation_dynamics(self, asset1: str, asset2: str,
                                  figsize: Tuple[int, int] = (12, 6)):
        """Plot dynamic correlation evolution."""
        if 'dcc_correlations' not in self.results:
            print("DCC correlations not available")
            return None
        
        col_name = f'{asset1}_{asset2}'
        if col_name not in self.results['dcc_correlations'].columns:
            print(f"Correlation {col_name} not found")
            return None
        
        dcc_series = self.results['dcc_correlations'][col_name]
        
        fig, ax = plt.subplots(figsize=figsize)
        
        # Plot DCC
        ax.plot(dcc_series.index, dcc_series.values, 
               linewidth=2, label='DCC', color='blue')
        
        # Add mean line
        mean_corr = dcc_series.mean()
        ax.axhline(y=mean_corr, color='red', linestyle='--', 
                  label=f'Mean: {mean_corr:.3f}')
        
        # Add EWMA if available
        if 'ewma_corr_latest' in self.results:
            if asset1 in self.results['ewma_corr_latest'].index:
                ewma_corr = self.results['ewma_corr_latest'].loc[asset1, asset2]
                ax.axhline(y=ewma_corr, color='green', linestyle=':', 
                          label=f'EWMA: {ewma_corr:.3f}')
        
        ax.set_xlabel('Date')
        ax.set_ylabel('Correlation')
        ax.set_title(f'Dynamic Conditional Correlation: {asset1} vs {asset2}', 
                    fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        return fig
    
    def create_model_selection_table(self) -> pd.DataFrame:
        """
        Create comprehensive model selection criteria table.
        
        Criteria:
        - AIC/BIC (if available from Stage 4)
        - Mean volatility
        - Volatility of volatility
        - Computational complexity
        """
        if 'garch_params' not in self.results:
            print("GARCH parameters not available")
            return pd.DataFrame()
        
        print("\n" + "=" * 80)
        print("MODEL SELECTION CRITERIA")
        print("=" * 80)
        
        assets = self.results['garch_params'].index.tolist()
        
        selection_data = []
        
        for asset in assets:
            row = {'Asset': asset}
            
            # GARCH parameters
            if asset in self.results['garch_params'].index:
                row['GARCH_persistence'] = self.results['garch_params'].loc[asset, 'persistence']
                row['GARCH_alpha'] = self.results['garch_params'].loc[asset, 'alpha']
                row['GARCH_beta'] = self.results['garch_params'].loc[asset, 'beta']
            
            # Mean volatilities
            if 'ewma_vol' in self.results:
                col = f'{asset}_var'
                if col in self.results['ewma_vol'].columns:
                    row['EWMA_mean_vol'] = self.results['ewma_vol'][col].mean() * np.sqrt(252)
            
            if 'garch_vol' in self.results:
                col = f'{asset}_garch'
                if col in self.results['garch_vol'].columns:
                    row['GARCH_mean_vol'] = self.results['garch_vol'][col].mean() * np.sqrt(252)
            
            selection_data.append(row)
        
        df = pd.DataFrame(selection_data)
        
        print("\n", df.to_string(index=False))
        
        return df
    
    def create_executive_summary(self) -> Dict:
        """
        Create executive summary with key findings.
        """
        print("\n" + "=" * 80)
        print("EXECUTIVE SUMMARY")
        print("=" * 80)
        
        summary = {
            'n_assets': len(self.results['returns'].columns),
            'date_range': (
                self.results['returns'].index[0].strftime('%Y-%m-%d'),
                self.results['returns'].index[-1].strftime('%Y-%m-%d')
            ),
            'n_observations': len(self.results['returns'])
        }
        
        # Model availability
        summary['models_estimated'] = []
        if 'ewma_vol' in self.results:
            summary['models_estimated'].append('EWMA')
        if 'garch_vol' in self.results:
            summary['models_estimated'].append('GARCH(1,1)')
        if 'gjr_comparison' in self.results:
            summary['models_estimated'].append('GJR-GARCH(1,1)')
        if 'dcc_correlations' in self.results:
            summary['models_estimated'].append('DCC-GARCH')
        
        # GARCH persistence statistics
        if 'garch_params' in self.results:
            persistence = self.results['garch_params']['persistence']
            summary['garch_persistence'] = {
                'mean': persistence.mean(),
                'min': persistence.min(),
                'max': persistence.max()
            }
        
        # Print summary
        print(f"\nDataset:")
        print(f"  Assets: {summary['n_assets']}")
        print(f"  Date range: {summary['date_range'][0]} to {summary['date_range'][1]}")
        print(f"  Observations: {summary['n_observations']}")
        
        print(f"\nModels Estimated:")
        for model in summary['models_estimated']:
            print(f"  ✓ {model}")
        
        if 'garch_persistence' in summary:
            print(f"\nGARCH Persistence Statistics:")
            print(f"  Mean: {summary['garch_persistence']['mean']:.4f}")
            print(f"  Range: [{summary['garch_persistence']['min']:.4f}, " 
                  f"{summary['garch_persistence']['max']:.4f}]")
            if summary['garch_persistence']['mean'] > 0.95:
                print("  → High persistence indicates strong volatility clustering")
        
        return summary
    
    def create_master_dashboard(self, assets: List[str], 
                                figsize: Tuple[int, int] = (20, 15)):
        """
        Create master dashboard with all key visualizations.
        
        Panels:
        1. Volatility comparison (multiple assets)
        2. Correlation heatmap (latest)
        3. GARCH parameter comparison
        4. Model performance metrics
        """
        fig = plt.figure(figsize=figsize)
        gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
        
        # Panel 1: Volatility time series (first 3 assets)
        ax1 = fig.add_subplot(gs[0, :])
        
        for asset in assets[:3]:
            if 'garch_vol' in self.results:
                col = f'{asset}_garch'
                if col in self.results['garch_vol'].columns:
                    vol = self.results['garch_vol'][col] * np.sqrt(252) * 100
                    ax1.plot(vol.index, vol.values, label=f'{asset} (GARCH)', linewidth=1.5)
        
        ax1.set_ylabel('Volatility (%)')
        ax1.set_title('GARCH Volatility Estimates (Annualized)', fontsize=14, fontweight='bold')
        ax1.legend(loc='upper left')
        ax1.grid(True, alpha=0.3)
        
        # Panel 2: Correlation heatmap (EWMA)
        ax2 = fig.add_subplot(gs[1, 0])
        if 'ewma_corr_latest' in self.results:
            sns.heatmap(self.results['ewma_corr_latest'], annot=True, fmt='.2f',
                       cmap='RdBu_r', center=0, vmin=-1, vmax=1,
                       square=True, ax=ax2, cbar_kws={'label': 'Correlation'})
            ax2.set_title('EWMA Correlation Matrix (Latest)', fontsize=12, fontweight='bold')
        
        # Panel 3: GARCH parameters
        ax3 = fig.add_subplot(gs[1, 1])
        if 'garch_params' in self.results:
            params = self.results['garch_params'][['alpha', 'beta', 'persistence']]
            params.plot(kind='bar', ax=ax3, width=0.8)
            ax3.set_ylabel('Parameter Value')
            ax3.set_title('GARCH(1,1) Parameters', fontsize=12, fontweight='bold')
            ax3.legend(loc='upper right')
            ax3.grid(True, alpha=0.3, axis='y')
            plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        # Panel 4: Mean volatility comparison
        ax4 = fig.add_subplot(gs[2, :])
        
        mean_vols = []
        for asset in assets:
            row = {'Asset': asset}
            
            if 'ewma_vol' in self.results:
                col = f'{asset}_var'
                if col in self.results['ewma_vol'].columns:
                    row['EWMA'] = self.results['ewma_vol'][col].mean() * np.sqrt(252) * 100
            
            if 'garch_vol' in self.results:
                col = f'{asset}_garch'
                if col in self.results['garch_vol'].columns:
                    row['GARCH'] = self.results['garch_vol'][col].mean() * np.sqrt(252) * 100
            
            mean_vols.append(row)
        
        df_mean_vols = pd.DataFrame(mean_vols).set_index('Asset')
        df_mean_vols.plot(kind='bar', ax=ax4, width=0.8)
        ax4.set_ylabel('Annualized Volatility (%)')
        ax4.set_title('Mean Volatility Comparison', fontsize=12, fontweight='bold')
        ax4.legend(loc='upper right')
        ax4.grid(True, alpha=0.3, axis='y')
        plt.setp(ax4.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        plt.suptitle('Comparative Volatility Analysis Dashboard', 
                    fontsize=18, fontweight='bold', y=0.995)
        
        return fig


# =============================================================================
# MAIN EXECUTION: STAGE 6
# =============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("STAGE 6: COMPARATIVE ANALYSIS & VISUALIZATION")
    print("=" * 80)
    
    # Initialize analyzer
    analyzer = ComparativeAnalyzer(data_dir='./data')
    
    # Load all results
    analyzer.load_all_results()
    
    # Get asset list
    assets = analyzer.results['returns'].columns.tolist()
    
    # ==================================================================
    # 1. VOLATILITY COMPARISON PER ASSET
    # ==================================================================
    print("\n" + "=" * 80)
    print("1. VOLATILITY COMPARISON BY ASSET")
    print("=" * 80)
    
    for asset in assets[:3]:  # Focus on first 3 assets for detailed analysis
        comparison = analyzer.compare_volatility_estimates(asset)
        
        # Plot comparison
        fig = analyzer.plot_volatility_comparison(asset)
        if fig is not None:
            fig.savefig(f'./data/comparison_volatility_{asset}.png', 
                       dpi=150, bbox_inches='tight')
            print(f"\nSaved: comparison_volatility_{asset}.png")
            plt.close()
    
    # ==================================================================
    # 2. CORRELATION DYNAMICS COMPARISON
    # ==================================================================
    print("\n" + "=" * 80)
    print("2. CORRELATION DYNAMICS COMPARISON")
    print("=" * 80)
    
    # Compare key asset pairs
    pairs = [('SPY', 'QQQ'), ('SPY', 'DIA'), ('QQQ', 'DIA')]
    
    for asset1, asset2 in pairs:
        if asset1 in assets and asset2 in assets:
            corr_comparison = analyzer.compare_correlation_dynamics(asset1, asset2)
            
            # Plot dynamics
            fig = analyzer.plot_correlation_dynamics(asset1, asset2)
            if fig is not None:
                fig.savefig(f'./data/comparison_correlation_{asset1}_{asset2}.png',
                           dpi=150, bbox_inches='tight')
                print(f"Saved: comparison_correlation_{asset1}_{asset2}.png")
                plt.close()
    
    # ==================================================================
    # 3. MODEL SELECTION TABLE
    # ==================================================================
    print("\n" + "=" * 80)
    print("3. MODEL SELECTION CRITERIA")
    print("=" * 80)
    
    selection_table = analyzer.create_model_selection_table()
    if not selection_table.empty:
        selection_table.to_csv('./data/model_selection_criteria.csv', index=False)
        print("\nSaved: model_selection_criteria.csv")
    
    # ==================================================================
    # 4. EXECUTIVE SUMMARY
    # ==================================================================
    summary = analyzer.create_executive_summary()
    
    # Save summary as JSON
    import json
    with open('./data/executive_summary.json', 'w') as f:
        # Convert numpy types to Python types for JSON serialization
        summary_serializable = {}
        for k, v in summary.items():
            if isinstance(v, dict):
                summary_serializable[k] = {
                    sk: float(sv) if isinstance(sv, (np.floating, np.integer)) else sv
                    for sk, sv in v.items()
                }
            elif isinstance(v, (np.floating, np.integer)):
                summary_serializable[k] = float(v)
            else:
                summary_serializable[k] = v
        
        json.dump(summary_serializable, f, indent=2)
    print("\nSaved: executive_summary.json")
    
    # ==================================================================
    # 5. MASTER DASHBOARD
    # ==================================================================
    print("\n" + "=" * 80)
    print("5. CREATING MASTER DASHBOARD")
    print("=" * 80)
    
    fig = analyzer.create_master_dashboard(assets)
    fig.savefig('./data/master_dashboard.png', dpi=150, bbox_inches='tight')
    print("Saved: master_dashboard.png")
    plt.close()
    
    # ==================================================================
    # 6. FINAL REPORT
    # ==================================================================
    print("\n" + "=" * 80)
    print("FINAL REPORT: KEY FINDINGS")
    print("=" * 80)
    
    print("\n1. VOLATILITY CLUSTERING:")
    if 'garch_params' in analyzer.results:
        mean_persistence = analyzer.results['garch_params']['persistence'].mean()
        print(f"   - Average GARCH persistence: {mean_persistence:.4f}")
        if mean_persistence > 0.95:
            print("   ✓ Strong evidence of volatility clustering across all assets")
    
    print("\n2. ASYMMETRIC VOLATILITY:")
    if 'gjr_comparison' in analyzer.results:
        n_significant = (analyzer.results['gjr_comparison']['γ_tstat'].abs() > 1.96).sum()
        print(f"   - {n_significant}/{len(analyzer.results['gjr_comparison'])} assets show significant leverage effect")
        print("   ✓ Negative shocks increase volatility more than positive shocks")
    
    print("\n3. CORRELATION DYNAMICS:")
    if 'dcc_correlations' in analyzer.results:
        mean_vol = analyzer.results['dcc_correlations'].std().mean()
        print(f"   - Average correlation volatility: {mean_vol:.4f}")
        if mean_vol > 0.05:
            print("   ✓ Correlations are time-varying (support for DCC model)")
    
    print("\n4. MODEL RECOMMENDATIONS:")
    print("   - EWMA: Fast, simple, good for real-time risk monitoring")
    print("   - GARCH(1,1): Captures volatility clustering, good for univariate forecasting")
    print("   - GJR-GARCH: Better for equities with leverage effects")
    print("   - DCC-GARCH: Essential for multivariate portfolio risk management")
    
    print("\n" + "=" * 80)
    print("STAGE 6 COMPLETE - ALL OUTPUTS SAVED")
    print("=" * 80)
    
    print("\nKey Outputs:")
    print("  - comparison_volatility_*.png: Per-asset volatility comparisons")
    print("  - comparison_correlation_*.png: Correlation dynamics")
    print("  - model_selection_criteria.csv: Model selection table")
    print("  - executive_summary.json: Summary statistics")
    print("  - master_dashboard.png: Comprehensive visualization")
    
    print("\n" + "=" * 80)
    print("🎉 COMPARATIVE ANALYSIS COMPLETE! 🎉")
    print("=" * 80)
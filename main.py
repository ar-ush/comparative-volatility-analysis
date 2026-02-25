import argparse
import sys
import warnings
from pathlib import Path
from datetime import datetime

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

# Import Config from src
from src.config import Config

# Import other modules
from src.data_collection import download_alpaca_data, DataPipeline
from src.returns_processing import ReturnCalculator
from src.ewma import EWMAEstimator
from src.garch import GARCHEstimator
from src.enhanced_garch import GARCHEstimatorEnhanced
from src.dcc_garch import DCCGARCHEstimator
from src.compartive_analysis import ComparativeAnalyzer
from src.correlation_dynamics import CorrelationDynamicsAnalyzer
from src.crisis_analysis import CrisisAnalyzer
from src.backtesting import ComprehensiveReporterComplete

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')


# =============================================================================
# STAGE FUNCTIONS (updated to use Config)
# =============================================================================

def run_stage1():
    """Stage 1: Data Collection from Alpaca."""
    print("\n" + "=" * 80)
    print("STAGE 1: DATA COLLECTION")
    print("=" * 80)
    
    # Use Config directly
    filepaths = download_alpaca_data(
        tickers=Config.TICKERS,
        api_key=Config.ALPACA_API_KEY,
        api_secret=Config.ALPACA_SECRET_KEY,
        start_date=Config.START_DATE,
        end_date=Config.END_DATE,
        output_dir=str(Config.DATA_DIR)
    )
    
    # Load and align
    pipeline = DataPipeline(max_stale_days=Config.MAX_STALE_DAYS)
    price_dict = {}
    
    for ticker, filepath in filepaths.items():
        try:
            series = pipeline.load_single_asset(filepath, ticker, price_col='Close')
            price_dict[ticker] = series
        except Exception as e:
            print(f"Error loading {ticker}: {e}")
    
    # Align prices
    df_aligned = pipeline.align_multiple_assets(price_dict, method='union')
    
    # Save using Config helper
    output_path = Config.get_filepath('aligned_prices.csv', 'data')
    df_aligned.to_csv(output_path)
    
    print(f"\n✓ Stage 1 complete: {len(df_aligned)} observations, {len(df_aligned.columns)} assets")
    print(f"✓ Saved: {output_path}")


def run_stage2():
    """Stage 2: Returns Processing."""
    print("\n" + "=" * 80)
    print("STAGE 2: RETURNS PROCESSING")
    print("=" * 80)
    
    # Load prices
    df_prices = pd.read_csv(Config.get_filepath('aligned_prices.csv', 'data'), 
                            index_col=0, parse_dates=True)
    
    # Calculate returns
    calc = ReturnCalculator(
        outlier_threshold=Config.OUTLIER_THRESHOLD,
        min_obs=Config.MIN_OBSERVATIONS
    )
    df_returns = calc.compute_log_returns(df_prices)
    
    # Compute statistics
    calc.compute_distribution_stats(df_returns)
    calc.print_summary()
    
    # Demean
    df_returns_demeaned = calc.demean_returns(df_returns)
    
    # Save
    df_returns.to_csv(Config.get_filepath('returns.csv', 'data'))
    df_returns_demeaned.to_csv(Config.get_filepath('returns_demeaned.csv', 'data'))
    
    print(f"\n✓ Stage 2 complete")


def run_stage3():
    """Stage 3: EWMA Volatility."""
    print("\n" + "=" * 80)
    print("STAGE 3: EWMA VOLATILITY")
    print("=" * 80)
    
    # Load returns
    df_returns = pd.read_csv(Config.get_filepath('returns_demeaned.csv', 'data'),
                             index_col=0, parse_dates=True)
    
    # Estimate EWMA
    ewma = EWMAEstimator(decay_factor=Config.EWMA_DECAY_DAILY)
    ewma.estimate_variance(df_returns)
    ewma.estimate_covariance(df_returns)
    ewma.print_summary_statistics(df_returns)
    
    # Save
    ewma.volatilities.to_csv(Config.get_filepath('ewma_volatilities.csv', 'data'))
    
    # Save last covariance/correlation
    cov_results = {
        'covariances': ewma.covariances,
        'correlations': ewma.correlations
    }
    
    last_cov = pd.DataFrame(
        cov_results['covariances'][-1],
        index=df_returns.columns,
        columns=df_returns.columns
    )
    last_corr = pd.DataFrame(
        cov_results['correlations'][-1],
        index=df_returns.columns,
        columns=df_returns.columns
    )
    
    last_cov.to_csv(Config.get_filepath('ewma_covariance_latest.csv', 'data'))
    last_corr.to_csv(Config.get_filepath('ewma_correlation_latest.csv', 'data'))
    
    print(f"\n✓ Stage 3 complete")


def run_stage4(assets_subset=None):
    """Stage 4: GARCH/GJR-GARCH."""
    print("\n" + "=" * 80)
    print("STAGE 4: GARCH/GJR-GARCH MODELING")
    print("=" * 80)
    
    # Load returns
    df_returns = pd.read_csv(Config.get_filepath('returns_demeaned.csv', 'data'),
                             index_col=0, parse_dates=True)
    
    # Subset if specified
    if assets_subset:
        df_returns = df_returns[[a for a in assets_subset if a in df_returns.columns]]
    
    # Estimate GARCH for each asset
    garch_results = {}
    garch_volatilities = pd.DataFrame(index=df_returns.index)
    all_params = []
    
    for asset in df_returns.columns:
        print(f"\n{'-' * 80}")
        print(f"Asset: {asset}")
        print(f"{'-' * 80}")
        
        # Standard GARCH
        garch_std = GARCHEstimatorEnhanced(model_type='standard')
        garch_std.estimate(df_returns[asset], compute_std_errors=True)
        
        # GJR-GARCH
        garch_gjr = GARCHEstimatorEnhanced(model_type='gjr')
        garch_gjr.estimate(df_returns[asset], compute_std_errors=True)
        
        # Store
        garch_results[asset] = {
            'standard': garch_std,
            'gjr': garch_gjr
        }
        
        # Use GJR if better AIC
        if garch_gjr.aic < garch_std.aic:
            garch_volatilities[f'{asset}_garch'] = np.sqrt(garch_gjr.fitted_variance)
            all_params.append({
                'asset': asset,
                **garch_gjr.params
            })
        else:
            garch_volatilities[f'{asset}_garch'] = np.sqrt(garch_std.fitted_variance)
            all_params.append({
                'asset': asset,
                **garch_std.params
            })
    
    # Save
    garch_volatilities.to_csv(Config.get_filepath('garch_volatilities.csv', 'data'))
    
    params_df = pd.DataFrame(all_params).set_index('asset')
    params_df.to_csv(Config.get_filepath('garch_parameters.csv', 'data'))
    
    print(f"\n✓ Stage 4 complete")


def run_stage5():
    """Stage 5: DCC-GARCH."""
    print("\n" + "=" * 80)
    print("STAGE 5: DCC-GARCH")
    print("=" * 80)
    
    # Load returns
    df_returns = pd.read_csv(Config.get_filepath('returns_demeaned.csv', 'data'),
                             index_col=0, parse_dates=True)
    
    # Estimate DCC
    dcc = DCCGARCHEstimator()
    dcc.estimate(df_returns)
    
    # Extract correlations
    assets = df_returns.columns.tolist()
    corr_df = pd.DataFrame(index=df_returns.index)
    
    for i, asset1 in enumerate(assets):
        for j, asset2 in enumerate(assets):
            if i < j:
                corr_series = dcc.get_correlation_time_series(asset1, asset2)
                corr_df[f'{asset1}_{asset2}'] = corr_series
    
    # Save
    corr_df.to_csv(Config.get_filepath('dcc_correlations_all.csv', 'data'))
    
    # Plot
    fig = dcc.plot_dynamic_correlations()
    fig.savefig(Config.get_filepath('dcc_correlations_time_series.png', 'plots'),
                dpi=Config.DPI, bbox_inches='tight')
    plt.close()
    
    print(f"\n✓ Stage 5 complete")


def run_stage6():
    """Stage 6: Comparative Analysis."""
    print("\n" + "=" * 80)
    print("STAGE 6: COMPARATIVE ANALYSIS")
    print("=" * 80)
    
    # Initialize analyzer
    analyzer = ComparativeAnalyzer(data_dir=str(Config.DATA_DIR))
    analyzer.load_all_results()
    
    # Get assets
    assets = analyzer.results['returns'].columns.tolist()
    
    # Volatility comparison
    for asset in assets[:3]:
        comparison = analyzer.compare_volatility_estimates(asset)
        
        fig = analyzer.plot_volatility_comparison(asset)
        if fig:
            fig.savefig(Config.get_filepath(f'comparison_volatility_{asset}.png', 'plots'),
                       dpi=Config.DPI, bbox_inches='tight')
            plt.close()
    
    # Correlation dynamics
    pairs = [(assets[0], assets[1]), (assets[0], assets[2])]
    for asset1, asset2 in pairs:
        if asset1 in assets and asset2 in assets:
            analyzer.compare_correlation_dynamics(asset1, asset2)
            
            fig = analyzer.plot_correlation_dynamics(asset1, asset2)
            if fig:
                fig.savefig(Config.get_filepath(f'comparison_correlation_{asset1}_{asset2}.png', 'plots'),
                           dpi=Config.DPI, bbox_inches='tight')
                plt.close()
    
    # Model selection
    selection_table = analyzer.create_model_selection_table()
    if not selection_table.empty:
        selection_table.to_csv(Config.get_filepath('model_selection_criteria.csv', 'data'), index=False)
    
    # Executive summary
    summary = analyzer.create_executive_summary()
    
    # Master dashboard
    fig = analyzer.create_master_dashboard(assets)
    fig.savefig(Config.get_filepath('master_dashboard.png', 'plots'),
                dpi=Config.DPI, bbox_inches='tight')
    plt.close()
    
    print(f"\n✓ Stage 6 complete")


def run_stage7():
    """Stage 7: Backtesting & Reporting."""
    print("\n" + "=" * 80)
    print("STAGE 7: BACKTESTING & REPORTING")
    print("=" * 80)
    
    # Correlation dynamics analysis
    print("\n--- Correlation Dynamics ---")
    corr_analyzer = CorrelationDynamicsAnalyzer(data_dir=str(Config.DATA_DIR))
    corr_analyzer.load_data()
    
    rolling_corrs = corr_analyzer.compute_rolling_correlations(window=Config.ROLLING_WINDOW)
    stability = corr_analyzer.analyze_correlation_stability(rolling_corrs)
    
    # Crisis analysis
    print("\n--- Crisis Analysis ---")
    crisis_analyzer = CrisisAnalyzer(data_dir=str(Config.DATA_DIR))
    crisis_analyzer.load_data()
    
    assets = crisis_analyzer.results['returns'].columns.tolist()
    
    for asset in assets[:3]:
        crisis_vol = crisis_analyzer.identify_crisis_periods_volatility(
            asset,
            threshold_std=Config.CRISIS_VOLATILITY_THRESHOLD,
            min_duration=Config.CRISIS_MIN_DURATION
        )
    
    summary = crisis_analyzer.create_crisis_summary_report()
    if not summary.empty:
        summary.to_csv(Config.get_filepath('crisis_summary_report.csv', 'data'), index=False)
    
    # Comprehensive reporting
    print("\n--- Comprehensive Reporting ---")
    reporter = ComprehensiveReporterComplete(data_dir=str(Config.DATA_DIR))
    reporter.load_all_data()
    
    # Realized volatility
    for asset in assets[:2]:
        try:
            rv, components = reporter.compute_realized_volatility_intraday(asset)
        except Exception as e:
            print(f"RV computation failed for {asset}: {e}")
    
    # Efficient frontiers
    try:
        frontiers = reporter.compare_efficient_frontiers_all_models()
    except Exception as e:
        print(f"Efficient frontier failed: {e}")
    
    # Computational benchmarks
    try:
        benchmarks = reporter.run_computational_benchmarks()
    except Exception as e:
        print(f"Benchmarks failed: {e}")
    
    print(f"\n✓ Stage 7 complete")


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Comparative Volatility Analysis Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --all                    # Run all stages
  python main.py --stages 1 2 3          # Run stages 1-3 only
  python main.py --stages 4 5 --asset SPY QQQ  # Run stages 4-5 for specific assets
        """
    )
    
    parser.add_argument('--stages', nargs='+', type=int,
                       help='Stages to run (1-7)', default=[])
    parser.add_argument('--all', action='store_true',
                       help='Run all stages')
    parser.add_argument('--asset', nargs='+', type=str,
                       help='Specific assets to analyze (for stages 4-6)')
    
    args = parser.parse_args()
    
    # Determine stages
    if args.all:
        stages_to_run = list(range(1, 8))
    elif args.stages:
        stages_to_run = args.stages
    else:
        print("No stages specified. Use --stages or --all")
        parser.print_help()
        return
    
    # Validate config
    Config.validate_config()
    Config.print_config()
    
    # Print header
    print("\n" + "=" * 80)
    print("STARTING ANALYSIS")
    print("=" * 80)
    print(f"\nStages to run: {stages_to_run}")
    if args.asset:
        print(f"Asset subset: {', '.join(args.asset)}")
    print()
    
    # Stage mapping (no config parameter needed)
    stage_functions = {
        1: run_stage1,
        2: run_stage2,
        3: run_stage3,
        4: lambda: run_stage4(args.asset),
        5: run_stage5,
        6: run_stage6,
        7: run_stage7,
    }
    
    # Run stages
    start_time = datetime.now()
    
    for stage_num in sorted(stages_to_run):
        if stage_num in stage_functions:
            try:
                stage_functions[stage_num]()
            except Exception as e:
                print(f"\n✗ Stage {stage_num} failed: {e}")
                import traceback
                traceback.print_exc()
        else:
            print(f"Invalid stage: {stage_num}")
    
    # Final summary
    elapsed = datetime.now() - start_time
    
    print("\n" + "=" * 80)
    print("ALL STAGES COMPLETE")
    print("=" * 80)
    print(f"\nTotal execution time: {elapsed}")
    print(f"\nOutputs saved to:")
    print(f"  Data: {Config.DATA_DIR}")
    print(f"  Plots: {Config.PLOTS_DIR}")
    print(f"  Reports: {Config.REPORTS_DIR}")
    print("\n🎉 Analysis complete! 🎉")


if __name__ == "__main__":
    main()
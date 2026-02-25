"""
Central configuration file for Comparative Volatility Analysis.

This file contains all configurable parameters used across the project.
"""

from pathlib import Path
import os


class Config:
    """Central configuration for the entire project."""
    
    # =========================================================================
    # PROJECT STRUCTURE
    # =========================================================================
    
    # Project root directory
    PROJECT_ROOT = Path(__file__).parent.parent
    
    # Data directories
    DATA_DIR = PROJECT_ROOT / "data"
    RESULTS_DIR = PROJECT_ROOT / "results"
    PLOTS_DIR = RESULTS_DIR / "plots"
    REPORTS_DIR = RESULTS_DIR / "reports"
    
    # Create directories if they don't exist
    @classmethod
    def create_directories(cls):
        """Create necessary directories."""
        for directory in [cls.DATA_DIR, cls.RESULTS_DIR, cls.PLOTS_DIR, cls.REPORTS_DIR]:
            directory.mkdir(parents=True, exist_ok=True)
    
    # =========================================================================
    # DATA SOURCE (ALPACA)
    # =========================================================================
    
    # IMPORTANT: In production, use environment variables!
    # export ALPACA_API_KEY="your_key"
    # export ALPACA_SECRET_KEY="your_secret"
    
    ALPACA_API_KEY = os.getenv('ALPACA_API_KEY', 'your_api_key')
    ALPACA_SECRET_KEY = os.getenv('ALPACA_SECRET_KEY', 'your_secret_key')
    
    # =========================================================================
    # ASSET UNIVERSE
    # =========================================================================
    
    # Default tickers
    TICKERS = ['SPY', 'DIA', 'QQQ', 'IWM', 'IEF', 'TLT', 'SHY', 'FXE', 'FXY', 'FXB']
    
    # Asset categories (for analysis)
    EQUITY_TICKERS = ['SPY', 'DIA', 'QQQ', 'IWM']
    RATES_TICKERS = ['SHY', 'IEF', 'TLT']
    FX_TICKERS = ['FXE', 'FXY', 'FXB']
    
    # =========================================================================
    # DATE RANGE
    # =========================================================================
    
    START_DATE = '2020-01-01'
    END_DATE = '2024-12-31'
    
    # =========================================================================
    # MODEL PARAMETERS
    # =========================================================================
    
    # EWMA Parameters
    EWMA_DECAY_DAILY = 0.94      # RiskMetrics standard for daily data
    EWMA_DECAY_MONTHLY = 0.97    # For monthly data
    EWMA_HALFLIFE_DAYS = 11      # Effective half-life
    
    # GARCH Parameters
    GARCH_INITIAL_PARAMS = {
        'omega': 0.01,   # Baseline variance
        'alpha': 0.05,   # ARCH effect
        'beta': 0.90     # GARCH persistence
    }
    
    # GJR-GARCH Parameters
    GJR_INITIAL_PARAMS = {
        'omega': 0.01,
        'alpha': 0.04,
        'gamma': 0.03,   # Leverage effect
        'beta': 0.90
    }
    
    # DCC-GARCH Parameters
    DCC_INITIAL_PARAMS = {
        'a': 0.01,       # Shock effect on correlation
        'b': 0.95        # Correlation persistence
    }
    
    # =========================================================================
    # RISK MANAGEMENT
    # =========================================================================
    
    # VaR Parameters
    VAR_CONFIDENCE_LEVELS = [0.95, 0.99]  # 95% and 99% VaR
    VAR_WINDOW = 250                       # Rolling window for backtesting
    
    # Crisis Detection
    CRISIS_VOLATILITY_THRESHOLD = 2.0      # Standard deviations above mean
    CRISIS_MIN_DURATION = 5                # Minimum days to qualify as crisis
    CRISIS_RETURN_PERCENTILE = 5.0         # Bottom 5% for extreme returns
    
    # =========================================================================
    # ANALYSIS PARAMETERS
    # =========================================================================
    
    # Correlation Analysis
    ROLLING_WINDOW = 60                    # Rolling correlation window (days)
    MIN_CORRELATION_PERIODS = 30           # Minimum observations required
    
    # Outlier Detection
    OUTLIER_THRESHOLD = 3.5                # Modified Z-score threshold
    MIN_OBSERVATIONS = 100                 # Minimum data points required
    
    # Portfolio Analysis
    ALLOW_SHORT_SELLING = False            # For efficient frontier
    EFFICIENT_FRONTIER_POINTS = 100        # Number of frontier points
    
    # =========================================================================
    # COMPUTATIONAL SETTINGS
    # =========================================================================
    
    # Optimization
    MAX_ITERATIONS = 1000                  # Maximum optimization iterations
    OPTIMIZATION_TOLERANCE = 1e-9          # Convergence tolerance
    
    # Parallel Processing (if needed)
    N_JOBS = -1                            # -1 = use all available cores
    
    # Memory Management
    MAX_STALE_DAYS = 5                     # Max forward-fill staleness
    
    # =========================================================================
    # PLOTTING SETTINGS
    # =========================================================================
    
    # Figure sizes
    FIGSIZE_SMALL = (10, 6)
    FIGSIZE_MEDIUM = (12, 8)
    FIGSIZE_LARGE = (15, 10)
    FIGSIZE_DASHBOARD = (20, 15)
    
    # DPI for saved figures
    DPI = 150
    
    # Style
    PLOT_STYLE = 'seaborn-v0_8'  # matplotlib style
    
    # Colors
    COLOR_PALETTE = 'tab10'
    
    # =========================================================================
    # OUTPUT SETTINGS
    # =========================================================================
    
    # File formats
    SAVE_CSV = True
    SAVE_PLOTS = True
    SAVE_JSON = True
    
    # Verbosity
    VERBOSE = True
    PRINT_DIAGNOSTICS = True
    
    # =========================================================================
    # VALIDATION SETTINGS
    # =========================================================================
    
    # Data validation thresholds
    MIN_PRICE = 0.01                       # Minimum valid price
    MAX_RETURN = 0.50                      # Maximum single-day return (50%)
    MIN_VARIANCE = 1e-10                   # Minimum variance to avoid numerical issues
    
    # Model validation
    MAX_PERSISTENCE = 0.9999               # Maximum GARCH persistence (stationarity)
    MIN_COVARIANCE_EIGENVALUE = -1e-8      # Tolerance for positive definiteness
    
    # =========================================================================
    # HELPER METHODS
    # =========================================================================
    
    @classmethod
    def get_filepath(cls, filename: str, subdir: str = "data") -> Path:
        """
        Get full filepath for a given filename.
        
        Parameters:
        -----------
        filename : str
            Name of the file
        subdir : str
            Subdirectory ('data', 'results', 'plots', 'reports')
        
        Returns:
        --------
        Path : Full path to file
        """
        subdir_map = {
            'data': cls.DATA_DIR,
            'results': cls.RESULTS_DIR,
            'plots': cls.PLOTS_DIR,
            'reports': cls.REPORTS_DIR
        }
        
        if subdir not in subdir_map:
            raise ValueError(f"Unknown subdirectory: {subdir}")
        
        return subdir_map[subdir] / filename
    
    @classmethod
    def get_output_filename(cls, prefix: str, asset: str = None, 
                           extension: str = 'csv', subdir: str = 'data') -> Path:
        """
        Generate standardized output filename.
        
        Examples:
        ---------
        >>> Config.get_output_filename('garch_volatility', 'SPY', 'csv', 'data')
        Path('f:/compartive-analysis/data/garch_volatility_SPY.csv')
        """
        if asset:
            filename = f"{prefix}_{asset}.{extension}"
        else:
            filename = f"{prefix}.{extension}"
        
        return cls.get_filepath(filename, subdir)
    
    @classmethod
    def validate_config(cls):
        """Validate configuration parameters."""
        errors = []
        
        # Check API keys
        if cls.ALPACA_API_KEY == 'your_api_key_here':
            errors.append("Alpaca API key not set")
        
        # Check date range
        from datetime import datetime
        try:
            start = datetime.strptime(cls.START_DATE, '%Y-%m-%d')
            end = datetime.strptime(cls.END_DATE, '%Y-%m-%d')
            if start >= end:
                errors.append("START_DATE must be before END_DATE")
        except ValueError:
            errors.append("Invalid date format (use YYYY-MM-DD)")
        
        # Check model parameters
        if not (0 < cls.EWMA_DECAY_DAILY < 1):
            errors.append("EWMA_DECAY_DAILY must be in (0, 1)")
        
        if cls.GARCH_INITIAL_PARAMS['alpha'] + cls.GARCH_INITIAL_PARAMS['beta'] >= 1:
            errors.append("Initial GARCH persistence >= 1 (non-stationary)")
        
        if errors:
            raise ValueError(f"Configuration errors:\n" + "\n".join(f"  - {e}" for e in errors))
        
        print("✓ Configuration validated successfully")
    
    @classmethod
    def print_config(cls):
        """Print current configuration."""
        print("=" * 80)
        print("CONFIGURATION SUMMARY")
        print("=" * 80)
        print(f"\nDirectories:")
        print(f"  Data:    {cls.DATA_DIR}")
        print(f"  Results: {cls.RESULTS_DIR}")
        print(f"  Plots:   {cls.PLOTS_DIR}")
        print(f"  Reports: {cls.REPORTS_DIR}")
        
        print(f"\nAssets: {', '.join(cls.TICKERS)}")
        print(f"Date Range: {cls.START_DATE} to {cls.END_DATE}")
        
        print(f"\nModel Parameters:")
        print(f"  EWMA decay: {cls.EWMA_DECAY_DAILY}")
        print(f"  GARCH initial: α={cls.GARCH_INITIAL_PARAMS['alpha']}, "
              f"β={cls.GARCH_INITIAL_PARAMS['beta']}")
        print(f"  DCC initial: a={cls.DCC_INITIAL_PARAMS['a']}, "
              f"b={cls.DCC_INITIAL_PARAMS['b']}")
        
        print("\n" + "=" * 80)


# Initialize directories on import
Config.create_directories()


# =============================================================================
# USAGE EXAMPLE
# =============================================================================

if __name__ == "__main__":
    # Validate configuration
    Config.validate_config()
    
    # Print configuration
    Config.print_config()
    
    # Example: Get file paths
    print("\nExample file paths:")
    print(f"Returns: {Config.get_filepath('returns.csv', 'data')}")
    print(f"GARCH vol for SPY: {Config.get_output_filename('garch_vol', 'SPY', 'csv', 'data')}")
    print(f"Dashboard plot: {Config.get_filepath('dashboard.png', 'plots')}")
# Comparative Volatility Analysis Framework

A Python framework for analyzing financial volatility using multiple econometric models: EWMA, GARCH, GJR-GARCH, and DCC-GARCH.

## 🎯 Overview

This project implements a complete pipeline for volatility modeling and risk analysis of financial time series, featuring:

- **Multiple Volatility Models**: EWMA, GARCH(1,1), GJR-GARCH(1,1), and DCC-GARCH
- **Statistical Rigor**: Maximum Likelihood Estimation with standard errors and diagnostic tests
- **Crisis Analysis**: Automated detection and analysis of market stress periods
- **Dynamic Correlations**: Time-varying correlation modeling with DCC-GARCH
- **Comprehensive Backtesting**: VaR backtesting, forecast evaluation, and model comparison
- **Production Ready**: Modular design with centralized configuration

## 📊 Features

### Volatility Models
- **EWMA**: Fast, non-parametric volatility estimation (RiskMetrics standard)
- **GARCH(1,1)**: Captures volatility clustering with MLE estimation
- **GJR-GARCH(1,1)**: Asymmetric model for leverage effects
- **DCC-GARCH**: Multivariate dynamic conditional correlations

### Analysis Capabilities
- Rolling volatility and correlation estimation
- Crisis period identification (volatility-based and return-based)
- Correlation asymmetry testing (up vs. down markets)
- Efficient frontier comparison across models
- Computational benchmarking

### Outputs
- Time series plots of volatility estimates
- Correlation heatmaps and dynamics
- Crisis analysis visualizations
- Model comparison dashboards
- Executive summary reports

## 🚀 Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/ar-ush/comparative-volatility-analysis.git
cd comparative-volatility-analysis

# Install dependencies
pip install -r requirements.txt
```

### Configuration

Edit `src/config.py` to set your Alpaca API credentials:

```python
ALPACA_API_KEY = 'your_api_key'
ALPACA_SECRET_KEY = 'your_secret_key'
```

### Run Analysis

```bash
# Run all stages
python main.py --all

# Run specific stages
python main.py --stages 1 2 3

# Analyze specific assets
python main.py --stages 4 5 --asset SPY QQQ
```

## 📁 Project Structure

```
comparative-volatility-analysis/
├── src/                          # Source code
│   ├── config.py                 # Central configuration
│   ├── data_collection.py        # Data loading and alignment
│   ├── returns_processing.py     # Return calculation and diagnostics
│   ├── ewma.py                   # EWMA volatility estimation
│   ├── garch.py                  # Standard GARCH(1,1)
│   ├── enhanced_garch.py         # GJR-GARCH with standard errors
│   ├── dcc_garch.py              # DCC-GARCH multivariate model
│   ├── compartive_analysis.py    # Model comparison framework
│   ├── correlation_dynamics.py   # Correlation analysis
│   ├── crisis_analysis.py        # Crisis detection and analysis
│   └── backtesting.py            # Backtesting and reporting
├── main.py                       # Main execution script
├── requirements.txt              # Python dependencies
└── README.md
```

## 🔧 Pipeline Stages

1. **Data Collection**: Download historical prices from Alpaca Markets
2. **Returns Processing**: Compute log-returns with distributional analysis
3. **EWMA Estimation**: Non-parametric volatility and covariance
4. **GARCH Modeling**: Univariate GARCH and GJR-GARCH with MLE
5. **DCC-GARCH**: Multivariate dynamic correlations
6. **Comparative Analysis**: Cross-model comparison and visualization
7. **Backtesting**: Crisis analysis, forecast evaluation, and reporting

## 📊 Key Results

The framework produces:

- **CSV Files**: Volatility forecasts, correlation matrices, model parameters
- **Plots**: Time series, heatmaps, scatter plots, distributions
- **Reports**: Executive summaries, crisis reports, model selection tables
- **Metrics**: AIC/BIC, forecast accuracy (RMSE, MAE, QLIKE), VaR backtests

## 🔬 Mathematical Framework

### GARCH(1,1)
$$\sigma_t^2 = \omega + \alpha \epsilon_{t-1}^2 + \beta \sigma_{t-1}^2$$

### GJR-GARCH(1,1)
$$\sigma_t^2 = \omega + (\alpha + \gamma I_{t-1}) \epsilon_{t-1}^2 + \beta \sigma_{t-1}^2$$

### DCC-GARCH
$$Q_t = (1-a-b)\bar{Q} + a(z_{t-1}z_{t-1}') + bQ_{t-1}$$
$$R_t = \text{diag}(Q_t)^{-1/2} Q_t \text{diag}(Q_t)^{-1/2}$$

## 📚 Dependencies

```
numpy>=1.21.0
pandas>=1.3.0
scipy>=1.7.0
matplotlib>=3.4.0
seaborn>=0.11.0
statsmodels>=0.13.0
alpaca-py>=0.8.0
```

## 📝 License

MIT License - see LICENSE file for details

## 🙏 Acknowledgments

- Alpaca Markets for data API
- NumPy, SciPy, and Pandas communities
- Financial econometrics research community

"""
Comparative Volatility Analysis Package

Stages:
1. Data Collection
2. Returns Processing
3. EWMA Volatility
4. GARCH/GJR-GARCH
5. DCC-GARCH
6. Comparative Analysis
7. Backtesting
"""

__version__ = "1.0.0"
__author__ = "Your Name"

# Make imports easier
from .data_collection import *
from .returns_processing import ReturnCalculator
from .ewma import EWMAEstimator
from .garch import GARCHEstimator
from .enhanced_garch import GARCHEstimatorEnhanced
from .dcc_garch import DCCGARCHEstimator
from .compartive_analysis import ComparativeAnalyzer
from .correlation_dynamics import CorrelationDynamicsAnalyzer
from .crisis_analysis import CrisisAnalyzer
from .backtesting import *
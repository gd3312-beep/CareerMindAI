"""
Pytest configuration.
Must set OpenMP environment before ANY library imports to prevent
segfault from PyTorch + XGBoost loading separate libomp on macOS.
"""

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

# Financial Time Series Forecasting using Deep Learning and Diffusion Models

This repository implements an end-to-end framework for forecasting financial time series using statistical analysis, deep learning, and diffusion-based generative models. The objective is to model complex temporal dependencies in noisy market data while explicitly accounting for uncertainty in future price movements.

## Project Overview

Financial time series exhibit non-linearity, non-stationarity, and high volatility, which limits the effectiveness of purely statistical forecasting methods. This project addresses these challenges by combining engineered financial indicators, sequence-based neural networks, and probabilistic diffusion models within a unified pipeline.

Historical Apple stock data is used as a reference case, but the system is designed to generalize to other assets.

## Technical Workflow

### Data Ingestion and Feature Engineering

Historical OHLC data is retrieved using the Yahoo Finance API. The preprocessing stage includes:
- Construction of rolling moving averages and rolling volatility features over 5, 20, and 60 day windows
- Statistical stationarity testing using the Augmented Dickey-Fuller test
- Feature normalization using Min-Max and standard scaling
- Sliding window sequence generation for supervised forecasting

### Exploratory Data Analysis

Exploratory analysis is performed to characterize market behavior and validate assumptions:
- Visualization of long-term price trends
- Analysis of return distributions to identify volatility regimes
- Correlation analysis between raw prices and engineered indicators

### Predictive Modeling

The forecasting stage compares three complementary modeling approaches:
- LSTM neural networks for deterministic sequence learning
- ARIMA models as classical statistical baselines
- A diffusion-based forecasting model built on a one-dimensional UNet architecture for probabilistic prediction

The diffusion model learns to reconstruct future price trajectories through iterative denoising, enabling uncertainty-aware forecasting rather than single-point estimates.

Data is split into training, validation, and test sets using time-aware partitioning to avoid information leakage.

## Evaluation Metrics

Models are evaluated using scale-independent and direction-sensitive metrics:
- Symmetric Mean Absolute Percentage Error (sMAPE)
- Mean Absolute Scaled Error (MASE)
- Directional accuracy of predicted price movements
- R-squared score in normalized space

Both quantitative metrics and visual comparisons between predicted and actual prices are used for evaluation.

## Usage

Run the full pipeline by executing `Diffusion_code.ipynb`.  
The primary interface for data preparation is the `FinancialDataPreprocessor` class.

```python
processor = FinancialDataPreprocessor(
    ticker="AAPL",
    start="2000-01-01",
    end="2025-11-01"
)

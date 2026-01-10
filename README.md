# Bridging Deterministic and Probabilistic Forecasting

This project provides a comprehensive framework for retrieving, analyzing, and predicting financial market data. By integrating statistical validation with deep learning architectures, the system transforms raw market volatility into structured predictive insights.

## Project Overview

Financial markets are characterized by non-linear patterns and high noise-to-signal ratios. This project addresses these challenges by implementing a robust data pipeline and a predictive model designed to capture long-term trends while accounting for short-term fluctuations.



## Technical Workflow

### 1. Data Ingestion and Engineering
The system utilizes the Yahoo Finance API to fetch historical OHLC (Open, High, Low, Close) data. The preprocessing layer includes:
* **Feature Engineering**: Calculation of rolling moving averages and volatility metrics over various time horizons (5, 20, and 60 days).
* **Statistical Testing**: Implementation of the Augmented Dickey-Fuller (ADF) test to evaluate the stationarity of the time series.
* **Feature Scaling**: Hybrid use of Min-Max and Standard scaling to ensure numerical stability for neural network training.

### 2. Exploratory Data Analysis (EDA)
Before modeling, the project performs an automated analysis of the asset's behavior:
* Visualizing price trends and volume spikes.
* Analyzing the distribution of daily returns to identify market anomalies.
* Generating correlation matrices to understand the relationships between different technical indicators.



### 3. Predictive Modeling
The core of the repository is a deep learning model that processes historical data sequences (windows) to forecast future price movements. The data is split into training, validation, and testing sets to ensure the model generalizes effectively to unseen market conditions.

## Performance Metrics

The model is evaluated using a suite of scale-independent statistical metrics:
* **sMAPE (Symmetric Mean Absolute Percentage Error)**: Provides a percentage-based error metric.
* **MASE (Mean Absolute Scaled Error)**: Compares the model's performance against a naive random-walk baseline.
* **Directional Accuracy**: Measures the percentage of time the model correctly predicts the market's trend (Up vs. Down).
* **R-Squared**: Quantifies the proportion of variance captured by the model.

## Getting Started

### Prerequisites
The implementation requires Python 3.x and the following libraries:
* **Data**: `pandas`, `numpy`, `yfinance`
* **Stats**: `scikit-learn`, `statsmodels`, `scipy`
* **Visualization**: `matplotlib`, `seaborn`

### Setup
1. Clone this repository.
2. Install the necessary dependencies via pip.
3. Open `Diffusion_code.ipynb` to execute the pipeline.

## Usage

The primary logic is handled by the `FinancialDataPreprocessor` class. You can modify the `ticker` parameter to analyze different stocks, ETFs, or cryptocurrencies.


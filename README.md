# Stock-Price-Prediction-
📈 LSTM Stock Price Prediction (PyTorch)

This project explores time-series forecasting of stock prices using a Long Short-Term Memory (LSTM) neural network implemented in PyTorch.

The model is trained on historical market data pulled using yfinance, where price data is standardised and converted into rolling sequence windows before being fed into a multi-layer LSTM. Predictions are evaluated against real prices using Root Mean Squared Error (RMSE) and visualised to highlight both trend-following behaviour and prediction error over time.

The goal of this project is not to predict or beat the stock market, but to develop a practical understanding of:
* How LSTM models handle sequential financial data
* Training dynamics and loss behaviour
* Model limitations when applied to noisy, real-world time series
* Proper evaluation and visualisation of predictions

The model was tested on multiple stocks (e.g. ADBE, AMD), which helped highlight where sequence models can track trends reasonably well and where they struggle during periods of higher volatility.

This project was initially inspired by an online tutorial and then adapted, rewritten, and extended for learning purposes.

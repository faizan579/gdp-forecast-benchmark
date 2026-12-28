# GDP Growth Forecasting Benchmark

Can a model forecast next-quarter US real GDP growth better than simple baselines?

## Method
- Data: `macrodata` from statsmodels (US quarterly, 1959-2009), works offline
- Walk-forward backtest over the last 60 quarters, refitting each quarter
- Models: last value, historical mean, ARIMA(2,0,0), Ridge on 4 lags of GDP, consumption and investment
- A test checks that features never use future values

## Results (error in percentage points, annualised; lower is better)
```
                   MAE   RMSE
ridge            1.603  2.101
arima            1.759  2.379
historical_mean  1.890  2.741
last_value       2.205  2.749
```
![Forecasts](forecast.png)

## Run
```
pip install -r requirements.txt
python src/forecast.py
pytest
```

## Limitations
The data is revised (not what forecasters saw at the time) and ends in 2009.
No significance test yet, so small gaps between models may be noise.

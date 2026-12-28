"""Walk-forward benchmark: forecast next-quarter US real GDP growth."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.datasets import macrodata
from statsmodels.tsa.arima.model import ARIMA

TEST_QUARTERS = 60
LAGS = 4


def load_growth() -> pd.DataFrame:
    """Annualised quarterly log growth of GDP, consumption and investment."""
    raw = macrodata.load_pandas().data
    idx = pd.PeriodIndex.from_fields(
        year=raw.year.astype(int), quarter=raw.quarter.astype(int), freq="Q")
    levels = raw[["realgdp", "realcons", "realinv"]].set_axis(idx)
    return (400 * np.log(levels).diff()).dropna()


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Row t holds only values known before quarter t (lags >= 1)."""
    cols = {f"{c}_lag{k}": df[c].shift(k)
            for c in df.columns for k in range(1, LAGS + 1)}
    return pd.DataFrame(cols, index=df.index)


def backtest(df: pd.DataFrame, test_size: int = TEST_QUARTERS) -> pd.DataFrame:
    """Refit every quarter on past data only, then forecast one step ahead."""
    X, y = make_features(df), df["realgdp"]
    rows = []
    for t in range(len(df) - test_size, len(df)):
        past = y.iloc[:t]
        ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20)))
        ridge.fit(X.iloc[LAGS:t], y.iloc[LAGS:t])
        arima = ARIMA(past.to_numpy(), order=(2, 0, 0)).fit()
        rows.append({
            "actual": y.iloc[t],
            "last_value": past.iloc[-1],
            "historical_mean": past.mean(),
            "arima": arima.forecast(1)[0],
            "ridge": ridge.predict(X.iloc[[t]])[0],
        })
    return pd.DataFrame(rows, index=df.index[-test_size:])


def score(pred: pd.DataFrame) -> pd.DataFrame:
    err = pred.drop(columns="actual").sub(pred["actual"], axis=0)
    out = pd.DataFrame({"MAE": err.abs().mean(), "RMSE": np.sqrt((err ** 2).mean())})
    return out.sort_values("RMSE").round(3)


def main() -> None:
    pred = backtest(load_growth())
    print(score(pred).to_string())
    ax = pred[["actual", "arima", "ridge"]].plot(figsize=(10, 4))
    ax.set_ylabel("Real GDP growth (% annualised)")
    plt.tight_layout()
    plt.savefig("forecast.png", dpi=150)


if __name__ == "__main__":
    main()

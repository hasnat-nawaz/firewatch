"""
TIME SERIES: weekly total fire detections over all forest blocks, forecast 1 and 4 weeks ahead.
Seasonal naive (same week last year) vs SARIMAX with yearly Fourier terms, on log1p counts.
Params are fit on 2012-2023 only; 2024-2026 is the test period. A final model on all data makes the
4-week outlook the API serves.
"""
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

FOURIER_K = 3
PERIOD = 52.18


# Weekly totals of today's detections across all blocks.
def weekly_counts(df):
    s = df.groupby("date")["fires_1d"].sum()
    return s.resample("W-SUN").sum().astype(float)


# Yearly sine/cosine terms for each week (lets ARIMA model the two fire seasons cheaply).
def fourier(index, start):
    t = ((index - start).days / 7).to_numpy()
    return pd.DataFrame({f"{f}{k}": fn(2 * np.pi * k * t / PERIOD) for k in range(1, FOURIER_K + 1)
                         for f, fn in (("s", np.sin), ("c", np.cos))}, index=index)


# Fit SARIMAX(1,0,1) + Fourier terms on log1p(counts).
def fit(y, X):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SARIMAX(np.log1p(y), exog=X, order=(1, 0, 1), trend="c").fit(disp=False)


# Compare models on the test weeks and return metrics plus a 4-week forecast with an 80% interval.
def run_timeseries(df, test_start="2024-01-01"):
    y = weekly_counts(df)
    X = fourier(y.index, y.index[0])
    cut = y.index >= pd.Timestamp(test_start)
    res = fit(y[~cut], X[~cut]).apply(np.log1p(y), exog=X)   # same params, now run over all weeks
    test_idx = np.flatnonzero(cut)[:-4]
    scale = np.mean(np.abs(y[~cut].to_numpy()[52:] - y[~cut].to_numpy()[:-52]))
    out = {}
    for h in (1, 4):
        preds = [np.expm1(res.get_prediction(start=i - h + 1, end=i, dynamic=True).predicted_mean.iloc[-1])
                 for i in test_idx]
        actual = y.iloc[test_idx].to_numpy()
        naive = y.shift(52).iloc[test_idx].to_numpy()
        out[f"h{h}"] = {"sarimax_mae": float(np.mean(np.abs(actual - np.array(preds)))),
                        "seasonal_naive_mae": float(np.mean(np.abs(actual - naive)))}
        out[f"h{h}"]["sarimax_mase"] = out[f"h{h}"]["sarimax_mae"] / scale
        out[f"h{h}"]["seasonal_naive_mase"] = out[f"h{h}"]["seasonal_naive_mae"] / scale

    final = fit(y, X)
    future = pd.date_range(y.index[-1] + pd.Timedelta(weeks=1), periods=4, freq="W-SUN")
    fc = final.get_forecast(4, exog=fourier(future, y.index[0]))
    ci = fc.conf_int(alpha=0.2)
    forecast = [{"week_ending": str(d.date()), "fires": round(float(np.expm1(m)), 1),
                 "low_80": round(float(max(np.expm1(lo), 0)), 1), "high_80": round(float(np.expm1(hi)), 1)}
                for d, m, lo, hi in zip(future, fc.predicted_mean, ci.iloc[:, 0], ci.iloc[:, 1], strict=True)]
    return out, forecast

## -*- coding: utf-8 -*-
# CDIO1 – Coastal Erosion Time Series Analysis (ampliado con FFT, ruptures, forecast)
# Autor: Genís + ampliación
# Contingut: Steps 1 + 2 + 3 + 4(FFT) + 5(rupctures) + 6(predicció)
# ----------------------------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from statsmodels.tsa.seasonal import seasonal_decompose
from scipy.fft import fft, ifft, fftfreq
from scipy.optimize import curve_fit
from datetime import timedelta

df = pd.read_csv("data/shoreline_distances_castefa_gava_prat_2017_2024.csv")
print("🔍 Estructura inicial del dataset:")
print(df.info())
print("\n📊 Primeres files:")
print(df.head())

df['date'] = pd.to_datetime(df['date'], errors='coerce')
pivot_df = df.pivot_table(index='date', columns='transect_id', values='distance_m', aggfunc='mean')
pivot_df.sort_index(inplace=True)
print("\n✅ Taula pivot creada correctament!")
print(f"Dimensions: {pivot_df.shape[0]} dates x {pivot_df.shape[1]} transectes\n")

nan_percent = pivot_df.isna().mean() * 100
threshold = 20
valid_transects = nan_percent[nan_percent < threshold].index
filtered_df = pivot_df[valid_transects]
print(f"✅ Transectes mantinguts: {len(valid_transects)} / {pivot_df.shape[1]}")

mean_series = filtered_df.mean(axis=1).sort_index()
mean_series.to_csv("castelldefels_mean_series.csv")

Q1 = mean_series.quantile(0.25)
Q3 = mean_series.quantile(0.75)
IQR = Q3 - Q1
outliers = (mean_series < (Q1 - 1.5 * IQR)) | (mean_series > (Q3 + 1.5 * IQR))

monthly_series = mean_series.resample('ME').mean().interpolate(method='linear')
ma_6 = monthly_series.rolling(window=6, center=True).mean()
ma_12 = monthly_series.rolling(window=12, center=True).mean()

X = np.arange(len(monthly_series)).reshape(-1, 1)
y = monthly_series.values
trend_model = LinearRegression().fit(X, y)
y_trend = trend_model.predict(X)
slope = trend_model.coef_[0]
r2_trend = trend_model.score(X, y)
rmse_trend = np.sqrt(mean_squared_error(y, y_trend))
print(f"\n📈 Regressió lineal (baseline):")
print(f"  Pendent: {slope:.6f} units/mes (~{slope*12:.3f} units/any)")
print(f"  R²: {r2_trend:.3f}")
print(f"  RMSE: {rmse_trend:.3f} units")

try:
    decomposition = seasonal_decompose(monthly_series, model='additive', period=12)
except Exception as e:
    print("⚠️ seasonal_decompose falló:", e)
    decomposition = None

ts = monthly_series.dropna()
n = len(ts)
t = np.arange(n)
X2 = t.reshape(-1, 1)
lin = LinearRegression().fit(X2, ts.values)
trend_for_fft = lin.predict(X2)
ts_detrended = ts.values - trend_for_fft
fft_vals = fft(ts_detrended)
freqs = fftfreq(n, d=1.0)
magnitude = np.abs(fft_vals)
pos_mask = freqs >= 0
pos_freqs = freqs[pos_mask]
pos_magnitude = magnitude[pos_mask]
periods = np.zeros_like(pos_freqs)
with np.errstate(divide='ignore', invalid='ignore'):
    periods = np.where(pos_freqs != 0, 1.0 / pos_freqs, np.inf)
top_n = 6
sorted_idx = np.argsort(pos_magnitude)[::-1]
top_idx = [i for i in sorted_idx if pos_freqs[i] != 0][:top_n]
top_periods = [(pos_freqs[i], periods[i], pos_magnitude[i]) for i in top_idx]
print("\n🔊 Top periodicitats detectades (freq cycles/mes, període mesos, magnitud):")
for f, p, mag in top_periods:
    print(f"  f={f:.6f}  -> període ≈ {p:.2f} mesos, magnitud={mag:.2f}")
frac = 0.10
thresh = pos_magnitude.max() * frac
fft_filtered = fft_vals.copy()
fft_filtered[np.abs(fft_vals) < thresh] = 0
cyclical = np.real(ifft(fft_filtered))
reconstructed = trend_for_fft + cyclical
fft_info = pd.DataFrame({'freq': pos_freqs[top_idx], 'period_months': periods[top_idx], 'magnitude': pos_magnitude[top_idx]})
fft_info.to_csv("fft_top_periods.csv", index=False)

rupture_date = pd.to_datetime("2020-02-01")
if rupture_date < ts.index[0] or rupture_date > ts.index[-1]:
    print("⚠️ La fecha de ruptura propuesta está fuera del rango de la serie mensual.")
    rupture_idx = int(n // 2)
    rupture_date = ts.index[rupture_idx]
else:
    rupture_idx = ts.index.get_indexer([rupture_date], method="nearest")[0]
    rupture_date = ts.index[rupture_idx]
    print(f"📅 Ruptura ajustada a la fecha más cercana: {rupture_date.strftime('%Y-%m-%d')}")
t_full = np.arange(len(ts))
step = (t_full >= rupture_idx).astype(float).reshape(-1, 1)
X_step = np.column_stack([t_full.reshape(-1, 1), step])
y_ts = ts.values
model_step = LinearRegression().fit(X_step, y_ts - cyclical)
pred_step_part = model_step.predict(X_step)
reconstructed_model1 = pred_step_part + cyclical
r2_m1 = r2_score(y_ts, reconstructed_model1)
rmse_m1 = np.sqrt(mean_squared_error(y_ts, reconstructed_model1))

def sigmoid(t, beta, k, t0):
    return beta / (1.0 + np.exp(-k * (t - t0)))
y_nocyc = y_ts - cyclical
p0 = [(y_nocyc.mean() - y_nocyc.min()), 0.5, rupture_idx]

def model_sigmoid_wrapper(t, a, b, beta, k, t0):
    return a * t + b + sigmoid(t, beta, k, t0)
try:
    popt, pcov = curve_fit(model_sigmoid_wrapper, t_full, y_nocyc, p0=[slope, 0.0, p0[0], p0[1], p0[2]], maxfev=20000)
    a_fit, b_fit, beta_fit, k_fit, t0_fit = popt
    trend_sigmoid = model_sigmoid_wrapper(t_full, *popt)
    reconstructed_model2 = trend_sigmoid + cyclical
    r2_m2 = r2_score(y_ts, reconstructed_model2)
    rmse_m2 = np.sqrt(mean_squared_error(y_ts, reconstructed_model2))
    sigmoid_ok = True
except Exception as e:
    print("⚠️ curve_fit no pudo ajustar la sigmoide:", e)
    popt = None
    reconstructed_model2 = trend_for_fft + cyclical
    r2_m2 = r2_score(y_ts, reconstructed_model2)
    rmse_m2 = np.sqrt(mean_squared_error(y_ts, reconstructed_model2))
    sigmoid_ok = False
print("\n🔎 Model comparison:")
print(f"Model 1 (Linear + Step + FFT):   R² = {r2_m1:.4f}, RMSE = {rmse_m1:.4f}")
print(f"Model 2 (Linear + Sigmoid + FFT):R² = {r2_m2:.4f}, RMSE = {rmse_m2:.4f}  (sigmoid_ok={sigmoid_ok})")

metrics = pd.DataFrame({'model': ['linear+step+fft', 'linear+sigmoid+fft'], 'r2': [r2_m1, r2_m2], 'rmse': [rmse_m1, rmse_m2]})
metrics.to_csv("model_comparison_metrics.csv", index=False)

n_future = 6
last_date = ts.index[-1]
future_dates = pd.date_range(last_date + pd.offsets.MonthBegin(1), periods=n_future, freq='ME')
t_future = np.arange(len(ts), len(ts) + n_future)
step_future = (t_future >= rupture_idx).astype(float).reshape(-1, 1)
X_future_step = np.column_stack([t_future.reshape(-1,1), step_future])
pred_step_future_part = model_step.predict(X_future_step)
signif_mask = np.abs(fft_vals) >= thresh
cyclical_future = np.zeros(n_future)
for k_idx in range(len(fft_vals)):
    if not signif_mask[k_idx]:
        continue
    coef = fft_vals[k_idx]
    freq = freqs[k_idx]
    cyclical_future += (coef * np.exp(2j * np.pi * freq * t_future)).real / n
pred_model1_future = pred_step_future_part + cyclical_future
if sigmoid_ok and popt is not None:
    a_fit, b_fit, beta_fit, k_fit, t0_fit = popt
    trend_future_sig = model_sigmoid_wrapper(t_future, *popt)
    pred_model2_future = trend_future_sig + cyclical_future
else:
    pred_trend_future = trend_model.predict(np.arange(len(monthly_series), len(monthly_series) + n_future).reshape(-1,1))
    pred_model2_future = pred_trend_future + cyclical_future
pred_df = pd.DataFrame({'date': future_dates, 'pred_model1': pred_model1_future, 'pred_model2': pred_model2_future})
pred_df.set_index('date', inplace=True)
pred_df.to_csv("shoreline_predictions_2025.csv")
print("\n✅ Prediccions guardades a 'shoreline_predictions_2025.csv'")

fig, axes = plt.subplots(4, 2, figsize=(16, 18))
fig.suptitle("CDIO1 – Coastal Erosion Time Series Analysis (Ampliat)", fontsize=18, fontweight='bold', y=0.95)
axes[0,0].plot(pivot_df.index, pivot_df.isna().mean(axis=1))
axes[0,0].set_title("Percentatge de NaNs al llarg del temps")
axes[0,0].grid(True, alpha=0.3)
axes[0,1].hist(nan_percent, bins=30, edgecolor='black')
axes[0,1].set_title("Distribució del % de NaNs per transecte")
axes[0,1].grid(True, alpha=0.3)
axes[1,0].plot(monthly_series.index, monthly_series.values, label='Serie mensual', alpha=0.6)
axes[1,0].plot(monthly_series.index, y_trend, color='red', linewidth=2, label='Trend linear')
axes[1,0].set_title("Sèrie mensual + trend lineal")
axes[1,0].legend()
axes[1,0].grid(True, alpha=0.3)
axes[1,1].plot(mean_series.index, mean_series.values, color='gray', linewidth=1)
axes[1,1].scatter(mean_series.index[outliers], mean_series[outliers], color='red', s=20)
axes[1,1].set_title(f"Outliers detectats ({outliers.sum()} punts)")
axes[1,1].grid(True, alpha=0.3)
axes[2,0].stem(pos_freqs, pos_magnitude, basefmt=" ")
axes[2,0].set_xlim(0, pos_freqs.max()*1.05)
axes[2,0].set_title("Espectre de freqüències (FFT)")
axes[2,0].grid(True, alpha=0.3)
axes[2,1].plot(ts.index, ts.values, label='Original mensual', alpha=0.6)
axes[2,1].plot(ts.index, reconstructed, color='orange', linewidth=1.5, label='Trend+FFT')
axes[2,1].set_title("Original vs reconstrucció (trend + FFT)")
axes[2,1].legend()
axes[2,1].grid(True, alpha=0.3)
axes[3,0].plot(ts.index, y_ts, label='Original', alpha=0.5)
axes[3,0].plot(ts.index, reconstructed_model1, label=f'Model 1 (step) R²={r2_m1:.3f}', linewidth=1.5)
axes[3,0].plot(ts.index, reconstructed_model2, label=f'Model 2 (sigmoid) R²={r2_m2:.3f}', linewidth=1.5)
axes[3,0].set_title("Comparativa models (fit)")
axes[3,0].legend()
axes[3,0].grid(True, alpha=0.3)
plot_start = ts.index[-24] if len(ts) > 24 else ts.index[0]
axes[3,1].plot(ts.index, y_ts, label='Últims observats', alpha=0.6)
axes[3,1].plot(pred_df.index, pred_df['pred_model1'], marker='o', linestyle='--', label='Pred Model 1')
axes[3,1].plot(pred_df.index, pred_df['pred_model2'], marker='o', linestyle='--', label='Pred Model 2')
axes[3,1].axvline(ts.index[-1], color='k', linestyle=':')
axes[3,1].set_title("Prediccions futures")
axes[3,1].legend()
axes[3,1].grid(True, alpha=0.3)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()

if decomposition is not None:
    decomposition.plot()
    plt.suptitle("Descomposició de la sèrie mensual", y=0.98)
    plt.tight_layout()
    plt.show()

resid_m1 = y_ts - reconstructed_model1
resid_m2 = y_ts - reconstructed_model2
plt.figure(figsize=(12, 4))
plt.plot(ts.index, resid_m1, label=f'Residus Model 1 (RMSE={rmse_m1:.3f})', alpha=0.8)
plt.plot(ts.index, resid_m2, label=f'Residus Model 2 (RMSE={rmse_m2:.3f})', alpha=0.8)
plt.legend()
plt.title("Residus dels models al període de fit")
plt.grid(True, alpha=0.3)
plt.show()

monthly_series.to_csv("castelldefels_monthly_series_clean.csv")
recon_df = pd.DataFrame({'date': ts.index, 'original': y_ts, 'trend_linear': trend_for_fft,
                         'cyclical': cyclical, 'reconstructed_model1': reconstructed_model1,
                         'reconstructed_model2': reconstructed_model2})
recon_df.set_index('date', inplace=True)
recon_df.to_csv("reconstructions_in_sample.csv")
print("\n✅ Tot guardat: fft_top_periods.csv, model_comparison_metrics.csv, shoreline_predictions_2025.csv, reconstructions_in_sample.csv")

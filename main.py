# ----------------------------------------------------------
# CDIO1 – Coastal Erosion Time Series Analysis
# Autor: Genís
# Contingut: Steps 1 + 2 + 3 (complet)
# Tots els gràfics junts en una sola finestra
# ----------------------------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from statsmodels.tsa.seasonal import seasonal_decompose

# ----------------------------------------------------------
# 1️⃣ LOAD AND PREPARE DATASET
# ----------------------------------------------------------

# Carreguem el dataset (modifica el nom segons el fitxer real)
df = pd.read_csv("data/shoreline_distances_castefa_gava_prat_2017_2024.csv")

print("🔍 Estructura inicial del dataset:")
print(df.info())
print("\n📊 Primeres files:")
print(df.head())

# Convertim la columna 'date' a datetime
df['date'] = pd.to_datetime(df['date'], errors='coerce')

# Creem la taula pivot
pivot_df = df.pivot_table(
    index='date',
    columns='transect_id',
    values='distance_m',
    aggfunc='mean'
)
pivot_df.sort_index(inplace=True)

print("\n✅ Taula pivot creada correctament!")
print(f"Dimensions: {pivot_df.shape[0]} dates x {pivot_df.shape[1]} transectes\n")

# ----------------------------------------------------------
# 2️⃣ INITIAL EXPLORATION
# ----------------------------------------------------------

# Percentatge de NaNs per cada transecte
nan_percent = pivot_df.isna().mean() * 100

# Filtrar transectes amb menys del 20% de NaNs
threshold = 20
valid_transects = nan_percent[nan_percent < threshold].index
filtered_df = pivot_df[valid_transects]

print(f"✅ Transectes mantinguts: {len(valid_transects)} / {pivot_df.shape[1]}")

# Crear la sèrie agregada (mitjana entre transectes vàlids)
mean_series = filtered_df.mean(axis=1)
mean_series.to_csv("castelldefels_mean_series.csv")

# ----------------------------------------------------------
# 3️⃣ ANALYSIS OF THE AGGREGATED SERIES
# ----------------------------------------------------------

# Outliers (mètode IQR)
Q1 = mean_series.quantile(0.25)
Q3 = mean_series.quantile(0.75)
IQR = Q3 - Q1
outliers = (mean_series < (Q1 - 1.5 * IQR)) | (mean_series > (Q3 + 1.5 * IQR))

# Resampling mensual i interpolació
monthly_series = mean_series.resample('M').mean().interpolate(method='linear')

# Mitjanes mòbils
ma_6 = monthly_series.rolling(window=6, center=True).mean()
ma_12 = monthly_series.rolling(window=12, center=True).mean()

# Regressió lineal
X = np.arange(len(monthly_series)).reshape(-1, 1)
y = monthly_series.values
model = LinearRegression().fit(X, y)
y_pred = model.predict(X)
slope = model.coef_[0]
r2 = model.score(X, y)
rmse = np.sqrt(mean_squared_error(y, y_pred))

print(f"\n📈 Regressió lineal:")
print(f"  Pendent: {slope:.6f} m/mes (~{slope*12:.3f} m/any)")
print(f"  R²: {r2:.3f}")
print(f"  RMSE: {rmse:.3f} m")

# Descomposició de la sèrie
decomposition = seasonal_decompose(monthly_series, model='additive', period=12)

# ----------------------------------------------------------
# 🎨 VISUALITZACIÓ: TOTS ELS PLOTS EN UNA MATEIXA FINESTRA
# ----------------------------------------------------------

fig, axes = plt.subplots(3, 2, figsize=(15, 12))
fig.suptitle("CDIO1 – Coastal Erosion Time Series Analysis", fontsize=16, fontweight='bold', y=0.95)

# (1,1) Percentatge de NaNs al llarg del temps
axes[0,0].plot(pivot_df.index, pivot_df.isna().mean(axis=1))
axes[0,0].set_title("Percentatge de NaNs al llarg del temps")
axes[0,0].set_xlabel("Data")
axes[0,0].set_ylabel("Proporció de NaNs")
axes[0,0].grid(True, alpha=0.3)

# (1,2) Distribució del % de NaNs per transecte
axes[0,1].hist(nan_percent, bins=30, edgecolor='black')
axes[0,1].set_title("Distribució del % de NaNs per transecte")
axes[0,1].set_xlabel("% NaNs")
axes[0,1].set_ylabel("Freqüència")
axes[0,1].grid(True, alpha=0.3)

# (2,1) Sèrie agregada original
axes[1,0].plot(mean_series.index, mean_series.values, color='blue', linewidth=1)
axes[1,0].set_title("Sèrie agregada de distància mitjana (erosió costanera)")
axes[1,0].set_xlabel("Data")
axes[1,0].set_ylabel("Distància (m)")
axes[1,0].grid(True, alpha=0.3)

# (2,2) Outliers detectats
axes[1,1].plot(mean_series.index, mean_series.values, color='gray', linewidth=1)
axes[1,1].scatter(mean_series.index[outliers], mean_series[outliers], color='red', s=20)
axes[1,1].set_title(f"Outliers detectats ({outliers.sum()} punts)")
axes[1,1].set_xlabel("Data")
axes[1,1].set_ylabel("Distància (m)")
axes[1,1].grid(True, alpha=0.3)

# (3,1) Sèrie mensual + mitjanes mòbils
axes[2,0].plot(monthly_series.index, monthly_series.values, label='Mensual', alpha=0.5)
axes[2,0].plot(ma_6.index, ma_6.values, label='Mitjana mòbil 6 mesos', linewidth=1.5)
axes[2,0].plot(ma_12.index, ma_12.values, label='Mitjana mòbil 12 mesos', linewidth=2)
axes[2,0].set_title("Sèrie mensual i mitjanes mòbils")
axes[2,0].set_xlabel("Data")
axes[2,0].set_ylabel("Distància (m)")
axes[2,0].legend()
axes[2,0].grid(True, alpha=0.3)

# (3,2) Tendència lineal
axes[2,1].plot(monthly_series.index, monthly_series.values, alpha=0.5, label='Mensual')
axes[2,1].plot(monthly_series.index, y_pred, color='red', linewidth=2, label='Tendència lineal')
axes[2,1].set_title(f"Tendència lineal (R²={r2:.3f})")
axes[2,1].set_xlabel("Data")
axes[2,1].set_ylabel("Distància (m)")
axes[2,1].legend()
axes[2,1].grid(True, alpha=0.3)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()

# Descomposició (gràfic separat)
decomposition.plot()
plt.suptitle("Descomposició de la sèrie mensual (Tendència, Estacionalitat, Residus)", y=0.98)
plt.tight_layout()
plt.show()


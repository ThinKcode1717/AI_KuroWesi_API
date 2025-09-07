import numpy as np
import pandas as pd
import tensorflow as tf 
from statsmodels.tsa.arima.model import ARIMA
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import joblib
import os

# Pastikan folder models ada
os.makedirs("models", exist_ok=True)

# 1. Generate data dummy (time series acak)
np.random.seed(42)
data = np.sin(np.linspace(0, 10 * np.pi, 100)) + np.random.normal(0, 0.1, 100)
dates = pd.date_range(start="2023-01-01", periods=len(data), freq="D")
df = pd.DataFrame({"Date": dates, "Value": data})
print("Data Dummy:\n", df.head())

# 2. Latih model ARIMA
print("\n[INFO] Melatih model ARIMA...")
model_arima = ARIMA(data, order=(1, 1, 1))
results_arima = model_arima.fit()
forecast_arima = results_arima.forecast(steps=5)
print("Prediksi ARIMA:", forecast_arima)

# Simpan model ARIMA
joblib.dump(results_arima, "models/arima_test_model.pkl")
print("Model ARIMA disimpan ke: models/arima_test_model.pkl")

# 3. Persiapkan data untuk LSTM
def create_dataset(data, window_size=5):
    X, y = [], []
    for i in range(len(data) - window_size):
        X.append(data[i:i+window_size])
        y.append(data[i+window_size])
    return np.array(X), np.array(y)

window_size = 5
X, y = create_dataset(data, window_size)
X = X.reshape((X.shape[0], X.shape[1], 1))  # Format [samples, time steps, features]

# 4. Latih model LSTM sederhana
print("\n[INFO] Melatih model LSTM...")
model_lstm = Sequential()
model_lstm.add(tf.keras.Input(shape=(window_size, 1)))
model_lstm.add(LSTM(50))
model_lstm.add(Dense(1))
model_lstm.compile(optimizer='adam', loss='mse')
model_lstm.fit(X, y, epochs=5, verbose=0)

# Prediksi dengan LSTM
last_sequence = X[-1].reshape((1, window_size, 1))
forecast_lstm = model_lstm.predict(last_sequence, verbose=0)
print("Prediksi LSTM:", forecast_lstm.flatten())

# Simpan model LSTM
model_lstm.save("models/lstm_test_model.keras")
print("Model LSTM disimpan ke: models/lstm_test_model.keras")
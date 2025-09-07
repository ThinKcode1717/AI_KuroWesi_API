import pandas as pd
import numpy as np
from pmdarima import auto_arima
from statsmodels.tsa.arima.model import ARIMA
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt

# 1. Load Data
data = pd.read_excel("data/raw/LogStok.xlsx")  # Ganti dengan path file Anda
data['Tanggal_Perubahan'] = pd.to_datetime(data['Tanggal_Perubahan'])

# 2. Resampling Data (Uji frekuensi berbeda)
frekuensi_resample = '1W'  # Coba: '2W', '3W', '1M', '2M', '3M'
resampled_data = data.groupby(['Nama_Item', pd.Grouper(
    key='Tanggal_Perubahan', freq=frekuensi_resample)])['Jumlah_Perubahan'].sum().reset_index()

# 3. Pilih Item untuk Prediksi (contoh: 'Resin Polyster')
item = resampled_data[resampled_data['Nama_Item'] ==
                      'Resin Polyster'].set_index('Tanggal_Perubahan')['Jumlah_Perubahan']

# 4. Split Data (80% train, 20% test)
train_size = int(len(item) * 0.8)
train, test = item[:train_size], item[train_size:]

# 5. Model ARIMA untuk Pola Linear
model_arima = auto_arima(train, seasonal=False,
                         stepwise=True, suppress_warnings=True)
pred_arima = model_arima.predict(n_periods=len(test))

# 6. Hitung Residual (Pola Non-Linear)
residual = test - pred_arima

# 7. Model LSTM untuk Residual
scaler = MinMaxScaler()
residual_scaled = scaler.fit_transform(residual.values.reshape(-1, 1))

# Siapkan data LSTM


def create_dataset(data, window=3):
    X, y = [], []
    for i in range(len(data)-window):
        X.append(data[i:i+window])
        y.append(data[i+window])
    return np.array(X), np.array(y)


window = 3
X, y = create_dataset(residual_scaled, window)
X = X.reshape((X.shape[0], X.shape[1], 1))

model_lstm = Sequential([
    LSTM(50, input_shape=(window, 1)),
    Dense(1)
])
model_lstm.compile(optimizer='adam', loss='mse')
model_lstm.fit(X, y, epochs=100, batch_size=16, verbose=0)

# Prediksi Residual dengan LSTM


def predict_lstm(model, data, window):
    data = data[-window:].reshape(1, window, 1)
    pred = model.predict(data, verbose=0)
    return pred


pred_lstm = []
for i in range(len(test)):
    if i < window:
        pred_lstm.append(0)  # Padding awal
    else:
        pred = predict_lstm(model_lstm, residual_scaled[i-window:i], window)
        pred_lstm.append(pred[0][0])
pred_lstm = scaler.inverse_transform(
    np.array(pred_lstm).reshape(-1, 1)).flatten()

# 8. Gabungkan Prediksi (Hybrid)
pred_hybrid = pred_arima + pred_lstm

# 9. Evaluasi
mae = mean_absolute_error(test, pred_hybrid)
rmse = np.sqrt(mean_squared_error(test, pred_hybrid))
print(f"Frekuensi: {frekuensi_resample} | MAE: {mae:.2f} | RMSE: {rmse:.2f}")

# 10. Visualisasi
plt.figure(figsize=(12, 6))
plt.plot(test.index, test, label='Aktual')
plt.plot(test.index, pred_hybrid, label='Prediksi Hybrid')
plt.title(f'Prediksi Stok (Frekuensi: {frekuensi_resample})')
plt.legend()
plt.show()

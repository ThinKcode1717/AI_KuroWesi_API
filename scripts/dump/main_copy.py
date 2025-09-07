import warnings
import tensorflow as tf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler

import joblib
import os

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'


warnings.filterwarnings("ignore")

# 1. Load Data


def load_data(file_path="data/raw/LogStok.xlsx"):
    df = pd.read_excel(file_path, sheet_name="Sheet1")
    df["Tanggal_Perubahan"] = pd.to_datetime(df["Tanggal_Perubahan"])
    df_pengurangan = df[df["Jenis_Perubahan"] == "Pengurangan"]
    return df_pengurangan

# 2. Preprocess Data


def get_valid_items(df, min_length=10):
    valid_items = []
    for name, group in df.groupby("Nama_Barang"):
        daily_usage = group.groupby("Tanggal_Perubahan")[
            "Jumlah_Perubahan"].sum().asfreq("D").fillna(0)
        if len(daily_usage) >= min_length:
            valid_items.append(name)
    return valid_items


# def preprocess_data(df, item_name, freq="D"):
#     item_df = df[df["Nama_Barang"] == item_name].copy()
#     if item_df.empty:
#         raise ValueError(f"Barang '{item_name}' tidak ditemukan di data.")

#     daily_usage = item_df.groupby("Tanggal_Perubahan")[
#         "Jumlah_Perubahan"].sum().asfreq(freq).fillna(0)
#     return daily_usage

def preprocess_data(df, item_name):
    item_df = df[df["Nama_Barang"] == item_name].copy()
    if item_df.empty:
        raise ValueError(f"Barang '{item_name}' tidak ditemukan di data.")

    # Hanya gunakan tanggal dan jumlah pengurangan, tidak paksa ke frekuensi harian
    event_usage = item_df.groupby("Tanggal_Perubahan")[
        "Jumlah_Perubahan"].sum()

    # # Urutkan berdasarkan tanggal
    # event_usage = event_usage.sort_index()

    # Interpolasi nilai hilang (misal: minggu tanpa penggunaan)
    event_usage = event_usage.interpolate(method="linear")

    return event_usage

# 3. Latih Model ARIMA


def train_arima(data, order=(2, 1, 2)):
    model = ARIMA(data, order=order)
    results = model.fit()
    return results

# 4. Latih Model LSTM dengan Parameter Terdokumentasi


def train_lstm(data, window_size=5, epochs=100, batch_size=32, learning_rate=0.001):
    """
    Fungsi untuk melatih model LSTM dengan parameter terstruktur:
    - Input Shape: (window_size, 1)
    - Units: 50
    - Epochs: 100
    - Batch Size: 32
    - Optimizer: Adam (lr=0.001)
    - Loss: MSE
    """

    if len(data) <= window_size:
        raise ValueError("Data tidak cukup untuk window size yang ditentukan.")

    # Normalisasi data
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(data.values.reshape(-1, 1))

    # Buat dataset window
    def create_dataset(data, window_size):
        X, y = [], []
        for i in range(len(data) - window_size):
            X.append(data[i:i+window_size])
            y.append(data[i+window_size])
        return np.array(X), np.array(y)

    X, y = create_dataset(scaled_data, window_size)
    # Format [samples, time steps, features]
    X = X.reshape((X.shape[0], X.shape[1], 1))

    # Definisi model LSTM
    model = Sequential()
    # Input shape: (window_size, 1)
    model.add(LSTM(50, input_shape=(window_size, 1)))
    model.add(Dense(1))

    # Kompilasi model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='mse',
        metrics=['mae']
    )

    # Pelatihan model
    model.fit(
        X, y,
        epochs=epochs,
        batch_size=batch_size,
        verbose=0,
        validation_split=0.2  # Validasi 20% dari data
    )

    return model, scaler, window_size

# 5. Simpan Model


def save_model(model, model_name="arima", item_name="Resin Butek"):
    os.makedirs("models", exist_ok=True)
    if model_name == "arima":
        joblib.dump(model, f"models/arima_{item_name}.pkl")
    elif model_name == "lstm":
        model.save(f"models/lstm_{item_name}.keras")

# 6. Prediksi ARIMA


def predict_arima(model, steps=5):
    forecast = model.get_forecast(steps=steps)
    return forecast.predicted_mean.tolist()

# 7. Prediksi LSTM
# def predict_lstm(model, data, scaler, window_size=5):
#     last_sequence = data[-window_size:].reshape(1, window_size, 1)
#     prediction = model.predict(last_sequence, verbose=0)
#     return scaler.inverse_transform(prediction)[0].tolist()


def predict_lstm(model, data, scaler, window_size=5, steps=5):
    predictions = []
    input_seq = data[-window_size:].reshape(1, window_size, 1)

    for _ in range(steps):
        pred = model.predict(input_seq, verbose=0)
        predictions.append(pred[0, 0])

        # Update input sequence: geser ke kiri dan tambahkan prediksi baru
        # input_seq = np.append(input_seq[:, 1:, :], [[pred]], axis=1)
        input_seq = np.concatenate(
            [input_seq[:, 1:, :], pred.reshape(1, 1, 1)], axis=1)

    # Inverse transform semua prediksi
    return scaler.inverse_transform(np.array(predictions).reshape(-1, 1)).flatten().tolist()

# 8. Visualisasi Hasil


# def plot_forecast(data, arima_pred, lstm_pred, steps=5):
#     plt.figure(figsize=(12, 6))
#     plt.plot(data.index, data.values, label="Data Historis")

#     future_dates = pd.date_range(
#         start=data.index[-1], periods=steps + 1, freq="D")[1:]
#     plt.plot(future_dates, arima_pred, label="Prediksi ARIMA", linestyle="--")
#     plt.plot(future_dates, lstm_pred, label="Prediksi LSTM", linestyle="-.")

#     plt.title("Prediksi Stok")
#     plt.xlabel("Tanggal")
#     plt.ylabel("Jumlah Penggunaan")
#     plt.legend()
#     plt.grid(True)
#     plt.tight_layout()
#     plt.show()

def plot_forecast(data, arima_pred, lstm_pred, steps=5):
    plt.figure(figsize=(14, 6))
    plt.plot(data.index, data.values, label="Data Historis")

    future_dates = pd.date_range(
        start=data.index[-1], periods=steps + 1, freq="D")[1:]

    plt.plot(future_dates, arima_pred, label="Prediksi ARIMA",
             linestyle="--", marker='o')
    plt.plot(future_dates, lstm_pred, label="Prediksi LSTM",
             linestyle="-.", marker='x')

    # Tambahkan label prediksi angka
    for i, date in enumerate(future_dates):
        plt.text(date, arima_pred[i], f"{arima_pred[i]:.1f}",
                 fontsize=8, ha='center', va='bottom', color='blue')
        plt.text(date, lstm_pred[i], f"{lstm_pred[i]:.1f}",
                 fontsize=8, ha='center', va='top', color='green')

    plt.title("Prediksi Stok Harian")
    plt.xlabel("Tanggal")
    plt.ylabel("Jumlah Penggunaan")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# 9. Fungsi Utama


def main():
    print("📦 Sistem Prediksi Stok Berbasis ARIMA & LSTM")
    print("Masukkan Nama Barang dan Jumlah Hari untuk Prediksi")

    # Input dari User
    df = load_data()
    valid_items = get_valid_items(df)
    if not valid_items:
        print("❌ Tidak ada item dengan data yang cukup untuk diprediksi.")
        return

    print("\n🗂️ Daftar Barang yang Memenuhi Syarat:")
    for item in valid_items:
        print("-", item)

    item_name = input("\n🔍 Masukkan Nama Barang: ").strip()
    if item_name not in valid_items:
        print("❌ Barang tidak valid.")
        return

    days_ahead = int(
        input("📅 Masukkan Jumlah Hari untuk Prediksi (min. 5): ") or "5")

    try:
        # Preprocessing
        daily_usage = preprocess_data(df, item_name)

        # Validasi Data
        if len(daily_usage) < 10:
            print("⚠️ Data terlalu sedikit untuk prediksi.")
            return

        print("\n📈 Data Historis:")
        print(daily_usage.tail())

        # ARIMA
        print("\n[ARIMA] Melatih model...")
        model_arima = train_arima(daily_usage)
        save_model(model_arima, "arima", item_name)
        pred_arima = predict_arima(model_arima, days_ahead)
        print("✅ Prediksi ARIMA:", pred_arima)

        # LSTM
        try:

            model_lstm, scaler, window_size = train_lstm(daily_usage)
            save_model(model_lstm, "lstm", item_name)

            # pred_lstm = predict_lstm(model_lstm, scaler.transform(
            #     daily_usage.values.reshape(-1, 1)), scaler)

            pred_lstm = predict_lstm(model_lstm, scaler.transform(
                daily_usage.values.reshape(-1, 1)), scaler, window_size, days_ahead)

            print("✅ Prediksi LSTM:", pred_lstm)

        except Exception as e:
            print("❌ LSTM Gagal:", str(e))
            pred_lstm = []

        # # Visualisasi
        # if input("\n📊 Tampilkan grafik? (y/n): ").lower() == "y":
        #     plot_forecast(daily_usage, pred_arima,
        #                   pred_lstm[:days_ahead], days_ahead)

        print("\n📊 Total Prediksi Selama", days_ahead, "Hari:")
        print(f"📌 Total ARIMA: {sum(pred_arima):.2f}")
        if pred_lstm and not all(np.isnan(pred_lstm)):
            print(f"📌 Total LSTM : {sum(pred_lstm):.2f}")

        # Visualisasi
        if input("\n📊 Tampilkan grafik? (y/n): ").lower() == "y":
            # Pastikan prediksi LSTM memiliki panjang yang sama dengan ARIMA
            if not pred_lstm:  # Jika prediksi LSTM kosong
                # Isi dengan NaN untuk plotting
                pred_lstm = [np.nan] * days_ahead
            plot_forecast(daily_usage, pred_arima, pred_lstm, days_ahead)

    except Exception as e:
        print("🚨 Kesalahan:", str(e))


if __name__ == "__main__":
    main()

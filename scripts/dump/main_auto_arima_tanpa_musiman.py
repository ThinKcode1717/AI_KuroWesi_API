import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pmdarima import auto_arima
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings

warnings.filterwarnings("ignore")


def load_data(file_path="data/raw/LogStok1.xlsx"):
    df = pd.read_excel(file_path, sheet_name="Sheet1")
    df["Tanggal_Perubahan"] = pd.to_datetime(df["Tanggal_Perubahan"])
    return df[df['Jenis_Perubahan'] == 'Digunakan']


def get_valid_items(data, freq='W', min_entries=10):
    valid_items = []
    for name, group in data.groupby('Nama_Barang'):
        entry_count = len(group)
        category = "Kurang" if entry_count < 10 else (
            "Cukup" if entry_count < 25 else "Bagus")
        usage = group.resample(freq, on='Tanggal_Perubahan')[
            'Jumlah_Perubahan'].sum().interpolate()
        if len(usage) >= min_entries:
            valid_items.append((name, entry_count, category))
    return valid_items


def preprocess_item(data, item_name, freq='W'):
    item_data = data[data['Nama_Barang'] == item_name].copy()
    series = item_data.resample(freq, on='Tanggal_Perubahan')[
        'Jumlah_Perubahan'].sum().interpolate()
    return series


def calculate_errors(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    epsilon = 1e-8
    smape = 100 * np.mean(
        2 * np.abs(y_pred - y_true) /
        (np.abs(y_true) + np.abs(y_pred) + epsilon)
    )
    accuracy = max(0, 100 - smape)
    return {"MAE": mae, "RMSE": rmse, "SMAPE": smape, "Accuracy (%)": accuracy}


# 🔁 Gunakan auto_arima untuk pelatihan ARIMA
def train_arima(train_series):
    print("🔍 Menentukan parameter ARIMA secara otomatis...")
    model = auto_arima(
        train_series,
        seasonal=False,
        stepwise=True,
        suppress_warnings=True,
        trace=False,
        error_action='ignore'
    )
    model.fit(train_series)
    return model


def predict_arima(model, steps):
    forecast = model.predict(n_periods=steps)
    return forecast


def train_lstm(residuals, look_back=5, epochs=100, batch_size=16):
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(residuals.values.reshape(-1, 1))

    X, y = [], []
    for i in range(len(data_scaled) - look_back):
        X.append(data_scaled[i:i+look_back])
        y.append(data_scaled[i+look_back])
    X, y = np.array(X), np.array(y)

    X = np.reshape(X, (X.shape[0], X.shape[1], 1))

    lstm_model = Sequential()
    lstm_model.add(LSTM(50, input_shape=(look_back, 1)))
    lstm_model.add(Dense(1))
    lstm_model.compile(optimizer='adam', loss='mse')

    early_stop = EarlyStopping(
        monitor='loss', patience=10, restore_best_weights=True)
    lstm_model.fit(X, y, epochs=epochs, batch_size=batch_size,
                   verbose=0, callbacks=[early_stop])

    return lstm_model, scaler, look_back


def predict_lstm(model, residuals, scaler, look_back, steps):
    data_scaled = scaler.transform(np.array(residuals).reshape(-1, 1))
    input_seq = data_scaled[-look_back:].reshape(1, look_back, 1)
    predictions = []

    for _ in range(steps):
        pred = model.predict(input_seq, verbose=0)
        predictions.append(pred[0, 0])
        input_seq = np.append(
            input_seq[:, 1:, :], pred.reshape(1, 1, 1), axis=1)

    pred_unscaled = scaler.inverse_transform(
        np.array(predictions).reshape(-1, 1)).flatten()
    return pred_unscaled


def hybrid_forecast(arima_forecast, lstm_residuals):
    return [a + r for a, r in zip(arima_forecast, lstm_residuals)]


def train_lstm_murni(data, look_back=5, epochs=100, batch_size=16):
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(data.values.reshape(-1, 1))

    X, y = [], []
    for i in range(len(data_scaled) - look_back):
        X.append(data_scaled[i:i+look_back])
        y.append(data_scaled[i+look_back])
    X, y = np.array(X), np.array(y)
    X = np.reshape(X, (X.shape[0], X.shape[1], 1))

    lstm_model = Sequential()
    lstm_model.add(LSTM(50, input_shape=(look_back, 1)))
    lstm_model.add(Dense(1))
    lstm_model.compile(optimizer='adam', loss='mse')

    early_stop = EarlyStopping(
        monitor='loss', patience=10, restore_best_weights=True)
    lstm_model.fit(X, y, epochs=epochs, batch_size=batch_size,
                   verbose=0, callbacks=[early_stop])

    return lstm_model, scaler, look_back


def predict_lstm_murni(model, data, scaler, look_back, steps):
    data_scaled = scaler.transform(np.array(data).reshape(-1, 1))
    input_seq = data_scaled[-look_back:].reshape(1, look_back, 1)
    predictions = []

    for _ in range(steps):
        pred = model.predict(input_seq, verbose=0)
        predictions.append(pred[0, 0])
        input_seq = np.append(
            input_seq[:, 1:, :], pred.reshape(1, 1, 1), axis=1)

    pred_unscaled = scaler.inverse_transform(
        np.array(predictions).reshape(-1, 1)).flatten()
    return pred_unscaled


def plot_forecast(data, test, arima_pred, lstm_resid, lstm_murni_pred, hybrid_pred, item_name):
    plt.figure(figsize=(14, 7))
    plt.plot(data.index, data.values, label='Historical')
    plt.plot(test.index, test.values, label='Actual Test')
    plt.plot(test.index, arima_pred, label='ARIMA Forecast')
    plt.plot(test.index, lstm_resid, label='LSTM Residual')
    plt.plot(test.index, lstm_murni_pred, label='LSTM Murni')
    plt.plot(test.index, hybrid_pred, label='Hybrid Forecast')
    plt.title(f"Stock Forecast for '{item_name}'")
    plt.xlabel("Date")
    plt.ylabel("Usage")
    plt.legend()
    plt.grid(True)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


def main():
    print("📦 Sistem Prediksi Stok Berbasis Hybrid ARIMA + LSTM")

    # Load data
    data = load_data()

    # Pilih frekuensi resampling
    print("\n📅 Pilih Frekuensi Resampling:")
    print("1. 1 Minggu (W)\n2. 2 Minggu (2W)\n3. 3 Minggu (3W)")
    print("4. 1 Bulan (M)\n5. 2 Bulan (2M)\n6. 3 Bulan (3M)")

    freq_choice = input("Masukkan nomor pilihan frekuensi (1-6): ").strip()
    freq_map = {
        "1": "W",
        "2": "2W",
        "3": "3W",
        "4": "M",
        "5": "2M",
        "6": "3M"
    }
    freq = freq_map.get(freq_choice, "M")  # Default: M (bulanan)

    valid_items = get_valid_items(data, freq=freq)

    if not valid_items:
        print("❌ Tidak ada item yang memenuhi syarat prediksi.")
        return

    print("\n🗂 Daftar Barang Tersedia untuk Prediksi:")
    for idx, (item, count, category) in enumerate(valid_items, 1):
        print(f"{idx}. {item} | Total Entry: {count} | Kategori: {category}")

    choice = input("\nPilih nomor barang untuk prediksi: ").strip()
    try:
        idx_choice = int(choice) - 1
        item_name = valid_items[idx_choice][0]
    except:
        print("Input tidak valid.")
        return

    # Preprocess data
    series = preprocess_item(data, item_name, freq=freq)

    # Split train-test
    train_size = int(len(series) * 0.8)
    train, test = series[:train_size], series[train_size:]

    # Train ARIMA (Auto ARIMA)
    print(f"\n📊 Melatih model ARIMA untuk item: {item_name}")
    arima_model = train_arima(train)
    arima_pred = predict_arima(arima_model, len(test))

    # Hitung residual
    residuals = test.values - arima_pred

    # Train LSTM (Residual)
    print("🧠 Melatih model LSTM untuk residual...")
    lstm_model, scaler, look_back = train_lstm(residuals)
    lstm_pred = predict_lstm(lstm_model, residuals,
                             scaler, look_back, len(test))

    # Train LSTM Murni
    print("🧠 Melatih model LSTM Murni...")
    lstm_murni_model, lstm_murni_scaler, look_back_murni = train_lstm_murni(
        train)
    lstm_murni_pred = predict_lstm_murni(
        lstm_murni_model, train, lstm_murni_scaler, look_back_murni, len(test))

    # Prediksi Hybrid
    hybrid_pred = hybrid_forecast(arima_pred, lstm_pred)

    # Tampilkan hasil prediksi
    print("\n🔍 Hasil Prediksi:")
    print(f"{'Tanggal':<12} {'Aktual':<10} {'ARIMA':<10} {'LSTM_Residual':<15} {'LSTM_Murni':<12} {'Hybrid':<10}")
    for i, date in enumerate(test.index):
        print(f"{date.strftime('%Y-%m'):<12} {test.values[i]:<10.2f} {arima_pred[i]:<10.2f} "
              f"{lstm_pred[i]:<15.2f} {lstm_murni_pred[i]:<12.2f} {hybrid_pred[i]:<10.2f}")

    # Evaluasi model
    errors = {
        "ARIMA": calculate_errors(test.values, arima_pred),
        "LSTM_Residual": calculate_errors(test.values, lstm_pred),
        "LSTM_Murni": calculate_errors(test.values, lstm_murni_pred),
        "Hybrid": calculate_errors(test.values, hybrid_pred)
    }

    print("\n📈 Hasil Evaluasi Model:")
    for model, metrics in errors.items():
        print(f"{model}: MAE={metrics['MAE']:.2f}, RMSE={metrics['RMSE']:.2f}, "
              f"SMAPE={metrics['SMAPE']:.2f}%, Accuracy={metrics['Accuracy (%)']:.2f}%")

    # Plot hasil
    show_plot = input("\nTampilkan grafik hasil prediksi? (y/n): ").lower()
    if show_plot == 'y':
        plot_forecast(series, test, arima_pred, lstm_pred,
                      lstm_murni_pred, hybrid_pred, item_name)


if __name__ == "__main__":
    main()

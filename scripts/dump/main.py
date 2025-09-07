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


def load_data(file_path="data/raw/LogStok.xlsx"):
    df = pd.read_excel(file_path, sheet_name="Sheet1")
    df["Tanggal_Perubahan"] = pd.to_datetime(df["Tanggal_Perubahan"])
    return df[df["Jenis_Perubahan"] == "Pengurangan"]


def get_valid_items(df, freq="W", min_entries=10):
    valid_items = []
    for name, group in df.groupby("Nama_Barang"):
        if len(group) < min_entries:
            continue
        usage = group.resample(freq, on="Tanggal_Perubahan")[
            "Jumlah_Perubahan"].sum().interpolate()
        if len(usage) >= min_entries:
            valid_items.append(name)
    return valid_items


def preprocess_data(df, item_name, freq="W"):
    item_df = df[df["Nama_Barang"] == item_name].copy()
    return item_df.resample(freq, on="Tanggal_Perubahan")["Jumlah_Perubahan"].sum().interpolate()


def calculate_errors(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    smape = 100 * np.mean(2 * np.abs(y_pred - y_true) /
                          (np.abs(y_true) + np.abs(y_pred)))
    accuracy = 100 - min(smape, 100)
    return {"MAE": mae, "RMSE": rmse, "SMAPE": smape, "Akurasi (%)": accuracy}


def train_arima(data):
    model = auto_arima(data, seasonal=False, stepwise=True,
                       suppress_warnings=True)
    model.fit(data)
    return model


def train_lstm(data, window_size=3, epochs=100, batch_size=16):
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(np.array(data).reshape(-1, 1))
    X, y = [], []
    for i in range(len(scaled_data) - window_size):
        X.append(scaled_data[i:i+window_size])
        y.append(scaled_data[i+window_size])
    X, y = np.array(X), np.array(y)
    X = X.reshape((X.shape[0], X.shape[1], 1))

    model = Sequential()
    model.add(LSTM(50, input_shape=(window_size, 1)))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')
    model.fit(X, y, epochs=epochs, batch_size=batch_size, verbose=0, validation_split=0.2,
              callbacks=[EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)])
    return model, scaler, window_size


def predict_lstm(model, data, scaler, window_size=3, steps=4):
    scaled_input = scaler.transform(np.array(data).reshape(-1, 1))
    current_input = scaled_input[-window_size:].reshape(1, window_size, 1)
    predictions = []
    for _ in range(steps):
        pred = model.predict(current_input, verbose=0)
        pred_value = scaler.inverse_transform(pred)[0][0]
        predictions.append(pred_value)
        current_input = np.append(
            current_input[0, 1:], pred).reshape(1, window_size, 1)
    return predictions


def hybrid_prediction(arima_pred, lstm_resid):
    return [a + r for a, r in zip(arima_pred, lstm_resid)]


def main():
    print("📦 Sistem Prediksi Stok Berbasis Hybrid ARIMA + LSTM")
    df = load_data()

    freq = "W"
    valid_items = get_valid_items(df, freq)
    if not valid_items:
        print("❌ Tidak ada item yang memenuhi syarat prediksi.")
        return

    print("\n🗂 Daftar Barang Tersedia untuk Prediksi:")
    for idx, item in enumerate(valid_items, 1):
        print(f"{idx}. {item}")

    choice = input("\nPilih nomor barang untuk prediksi: ").strip()
    try:
        choice_idx = int(choice) - 1
        item_name = valid_items[choice_idx]
    except:
        print("Input tidak valid.")
        return

    data_series = preprocess_data(df, item_name, freq)
    train_size = int(len(data_series) * 0.8)
    train, test = data_series[:train_size], data_series[train_size:]

    print(f"\n📊 Melatih model ARIMA dan LSTM untuk item: {item_name}")
    model_arima = train_arima(train)
    arima_fitted = model_arima.predict_in_sample()
    residual = train.values - arima_fitted

    model_lstm, scaler, window_size = train_lstm(residual)

    arima_pred = model_arima.predict(n_periods=len(test))
    lstm_pred = predict_lstm(model_lstm, residual,
                             scaler, window_size, len(test))
    hybrid_pred = hybrid_prediction(arima_pred, lstm_pred)

    print("\n📈 Hasil Prediksi:")
    print("Tanggal\t\tARIMA\t\tLSTM Residual\tHybrid")
    for idx, date in enumerate(test.index):
        print(
            f"{date.date()}\t{arima_pred[idx]:.2f}\t\t{lstm_pred[idx]:.2f}\t\t{hybrid_pred[idx]:.2f}")

    print("\n📊 Evaluasi Model:")
    errors = {
        "ARIMA": calculate_errors(test.values, arima_pred),
        "LSTM": calculate_errors(test.values, lstm_pred),
        "Hybrid": calculate_errors(test.values, hybrid_pred),
    }
    for model, err in errors.items():
        print(
            f"{model}: MAE={err['MAE']:.2f}, RMSE={err['RMSE']:.2f}, SMAPE={err['SMAPE']:.2f}%, Akurasi={err['Akurasi (%)']:.2f}%")

    plot = input("\nTampilkan grafik prediksi? (y/n): ").strip().lower()
    if plot == 'y':
        future_steps = len(test)
        plot_forecast(data_series, arima_pred, lstm_pred,
                      hybrid_pred, future_steps)


def plot_forecast(data, arima_pred, lstm_pred, hybrid_pred, forecast_steps=4):
    plt.figure(figsize=(14, 6))
    plt.plot(data.index, data.values, label="Data Historis", marker='o')

    future_dates = pd.date_range(
        start=data.index[-1], periods=forecast_steps + 1, freq="W")[1:]

    plt.plot(future_dates, arima_pred, label="Prediksi ARIMA",
             linestyle="--", marker='s')
    plt.plot(future_dates, lstm_pred, label="Prediksi LSTM Residual",
             linestyle="-.", marker='^')
    plt.plot(future_dates, hybrid_pred, label="Prediksi Hybrid",
             linestyle=":", marker='D')

    for i, date in enumerate(future_dates):
        plt.text(date, arima_pred[i], f"{arima_pred[i]:.1f}",
                 ha='center', va='bottom')
        plt.text(date, lstm_pred[i], f"{lstm_pred[i]:.1f}",
                 ha='center', va='top')
        plt.text(date, hybrid_pred[i], f"{hybrid_pred[i]:.1f}",
                 ha='center', va='bottom', fontsize=8)

    plt.title(f"Prediksi Stok Item '{data.name}' per Minggu")
    plt.xlabel("Tanggal")
    plt.ylabel("Jumlah Penggunaan")
    plt.legend()
    plt.grid(True)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()

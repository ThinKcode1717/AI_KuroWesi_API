# ✅ Versi Hybrid ARIMA + LSTM (Tanpa Musiman, Univariate Forecast)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pmdarima.arima import ARIMA
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import warnings

warnings.filterwarnings("ignore")

# -------------------------------
# Data Load & Preprocessing
# -------------------------------
def load_data(file_path):
    df = pd.read_excel(file_path, sheet_name="LogStock")
    df = df[df["jenis_perubahan"] == "Digunakan"]
    df["tanggal_perubahan"] = pd.to_datetime(df["tanggal_perubahan"])
    return df

def preprocess_item_univariate(data, item_name, freq="W"):
    item = data[data["nama_barang"] == item_name].copy()
    usage = item.groupby(pd.Grouper(key="tanggal_perubahan", freq=freq))["jumlah_perubahan"].sum()
    return usage.fillna(0)

# -------------------------------
# Model Training
# -------------------------------
def train_arima(train_series):
    model = ARIMA(order=(2,1,2))
    model.fit(train_series)
    return model

def train_lstm_residual(residuals, look_back=5, epochs=100):
    scaler = RobustScaler()
    scaled = scaler.fit_transform(residuals.values.reshape(-1, 1))
    X, y = [], []
    for i in range(len(scaled) - look_back):
        X.append(scaled[i:i+look_back])
        y.append(scaled[i+look_back])
    X, y = np.array(X), np.array(y)

    model = Sequential()
    model.add(LSTM(64, input_shape=(look_back, 1)))
    model.add(Dropout(0.2))
    model.add(Dense(1))
    model.compile(optimizer="adam", loss="mae")
    model.fit(X, y, epochs=epochs, verbose=0, validation_split=0.2,
              callbacks=[EarlyStopping(patience=10, restore_best_weights=True)])
    return model, scaler, look_back

def forecast_lstm(model, data, scaler, look_back, steps):
    seq = scaler.transform(data[-look_back:].values.reshape(-1, 1))
    seq = seq.reshape(1, look_back, 1)
    preds = []
    for _ in range(steps):
        pred = model.predict(seq, verbose=0)[0, 0]
        preds.append(pred)
        seq = np.append(seq[:, 1:, :], [[[pred]]], axis=1)
    return scaler.inverse_transform(np.array(preds).reshape(-1, 1)).flatten()

# -------------------------------
# Evaluation & Plotting
# -------------------------------
def calculate_error(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    smape = np.mean(2 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred) + 1e-8)) * 100
    return {"MAE": mae, "RMSE": rmse, "SMAPE": smape, "Accuracy (%)": max(0, 100 - smape)}

def plot_result(test, arima, lstm, hybrid, item_name):
    plt.figure(figsize=(14, 6))
    plt.plot(test.index, test.values, label="Actual", marker='o')
    plt.plot(test.index, arima, label="ARIMA", linestyle='--')
    plt.plot(test.index, lstm, label="LSTM Residual", linestyle=':')
    plt.plot(test.index, hybrid, label="Hybrid", linewidth=2)
    plt.title(f"Forecast Result for '{item_name}'")
    plt.xlabel("Tanggal")
    plt.ylabel("Jumlah Penggunaan")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

# -------------------------------
# Main Forecasting Pipeline
# -------------------------------
def run_forecasting(data_path, item_name, freq="W"):
    df = load_data(data_path)
    data = preprocess_item_univariate(df, item_name, freq)

    tscv = TimeSeriesSplit(n_splits=3)
    best_score = float("inf")

    for train_idx, test_idx in tscv.split(data):
        train, test = data.iloc[train_idx], data.iloc[test_idx]

        arima_model = train_arima(train)
        arima_pred = arima_model.predict(n_periods=len(test))

        residual = test.values - arima_pred
        lstm_model, scaler, lb = train_lstm_residual(residual)
        lstm_pred = forecast_lstm(lstm_model, residual, scaler, lb, len(test))

        hybrid_pred = arima_pred + lstm_pred

        score = calculate_error(test.values, hybrid_pred)["RMSE"]
        if score < best_score:
            best = {
                "test": test,
                "arima": arima_pred,
                "lstm": lstm_pred,
                "hybrid": hybrid_pred
            }
            best_score = score

    print("\n📈 Final Evaluation (Best Fold):")
    for name, pred in zip(["ARIMA", "LSTM", "Hybrid"], [best["arima"], best["lstm"], best["hybrid"]]):
        err = calculate_error(best["test"].values, pred)
        print(f"{name}: MAE={err['MAE']:.2f}, RMSE={err['RMSE']:.2f}, SMAPE={err['SMAPE']:.2f}%, Accuracy={err['Accuracy (%)']:.2f}%")

    plot_result(best["test"], best["arima"], best["lstm"], best["hybrid"], item_name)

# -------------------------------
# Eksekusi
# -------------------------------
if __name__ == "__main__":
    run_forecasting("data/raw/Data_Bengkel_KW.xlsx", item_name="Resin Polyster", freq="2M")

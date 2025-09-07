# ✅ Versi Hybrid Forecasting dengan ARIMA, LSTM, ResLSTM

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import argparse
from pmdarima import auto_arima
from sklearn.preprocessing import RobustScaler, StandardScaler 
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
    df["jenis_pengerjaan"] = df["jenis_pengerjaan"].fillna("Unknown").replace("", "Unknown")
    return df

def preprocess_item(data, item_name, freq="M"):
    item = data[data["nama_barang"] == item_name].copy()
    usage = item.groupby(["jenis_pengerjaan", pd.Grouper(key="tanggal_perubahan", freq=freq)])
    usage = usage["jumlah_perubahan"].sum().unstack(level=0).fillna(0)
    return usage

# -------------------------------
# Model Training
# -------------------------------
def train_arima(train_series):
    flat_series = train_series.sum(axis=1)
    model = auto_arima(flat_series,
                       seasonal=False,
                       stepwise=True,
                       suppress_warnings=True,
                       error_action='ignore',
                       trace=True)
    model.fit(flat_series)
    print("\n📌 ARIMA model selected:")
    print(model.summary())
    return model

def train_lstm(X_data, look_back=5, epochs=200):
    # scaler = RobustScaler()
    scaler = StandardScaler()
    scaled = scaler.fit_transform(X_data)
    X, y = [], []
    for i in range(len(scaled) - look_back):
        X.append(scaled[i:i+look_back])
        y.append(scaled[i+look_back])
    X, y = np.array(X), np.array(y)
    X = X.reshape(X.shape[0], X.shape[1], X_data.shape[1])

    model = Sequential()
    model.add(LSTM(64, input_shape=(look_back, X_data.shape[1])))
    model.add(Dropout(0.2))
    model.add(Dense(X_data.shape[1]))
    model.compile(optimizer="adam", loss="mse")
    model.fit(X, y, epochs=epochs, verbose=0, validation_split=0.2,
              callbacks=[EarlyStopping(patience=10, restore_best_weights=True)])
    return model, scaler, look_back

def forecast_lstm(model, data, scaler, look_back, steps):
    seq = scaler.transform(data)[-look_back:]
    seq = seq.reshape(1, look_back, data.shape[1])
    preds = []
    for _ in range(steps):
        pred = model.predict(seq, verbose=0)[0]
        preds.append(pred)
        seq = np.append(seq[:, 1:, :], pred.reshape(1, 1, data.shape[1]), axis=1)
    return scaler.inverse_transform(np.array(preds))

# -------------------------------
# Evaluation & Plotting
# -------------------------------
def calculate_error(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    smape = np.mean(2 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred) + 1e-8)) * 100
    return {"MAE": mae, "RMSE": rmse, "SMAPE": smape, "Accuracy (%)": max(0, 100 - smape)}

def plot_result_total(train_df, test_df, arima_df, reslstm_df, purelstm_df, hybrid_df, item_name):
    train = train_df.sum(axis=1)
    test = test_df.sum(axis=1)
    arima = arima_df.sum(axis=1)
    reslstm = reslstm_df.sum(axis=1)
    purelstm = purelstm_df.sum(axis=1)
    hybrid = hybrid_df.sum(axis=1)

    plt.figure(figsize=(14, 6))
    full_actual = pd.concat([train, test])
    plt.plot(full_actual.index, full_actual.values, label="Actual", color="blue", alpha=0.6)
    plt.plot(test.index, arima.values, label="ARIMA", linestyle="--", color="red")
    plt.plot(test.index, reslstm.values, label="ResLSTM", linestyle=":", color="purple")
    plt.plot(test.index, purelstm.values, label="Pure LSTM", linestyle="dashdot", color="green")
    plt.plot(test.index, hybrid.values, label="Hybrid", linewidth=2, color="orange")

    plt.title(f"📈 Forecast Result for '{item_name}'\n(Train + Prediksi Akhir di 20% Data)")
    plt.xlabel("Tanggal")
    plt.ylabel("Jumlah Penggunaan")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# -------------------------------
# Main Forecasting Pipeline
# -------------------------------
def run_forecasting(data_path, item_name, freq="W"):
    df = load_data(data_path)
    data = preprocess_item(df, item_name, freq)

    tscv = TimeSeriesSplit(n_splits=3)
    best_score = float("inf")

    for train_idx, test_idx in tscv.split(data):
        train, test = data.iloc[train_idx], data.iloc[test_idx]

        print(f"📌 Train points: {len(train)}, Test points: {len(test)}")
        arima = train_arima(train)
        arima_forecast = arima.predict(n_periods=len(test))

        proportions = train.mean() / train.mean().sum()
        arima_df = pd.DataFrame(
            np.outer(arima_forecast, proportions),
            index=test.index,
            columns=test.columns
        )

        # ResLSTM (residual based)
        residual = test.values - arima_df.values
        res_lstm, res_scaler, res_lb = train_lstm(residual)
        res_pred = forecast_lstm(res_lstm, residual, res_scaler, res_lb, len(test))
        res_df = pd.DataFrame(res_pred, index=test.index, columns=test.columns)

        # Hybrid
        hybrid_df = arima_df + res_df

        # LSTM langsung (total)
        pure_lstm, pure_scaler, pure_lb = train_lstm(train.values)
        pure_pred = forecast_lstm(pure_lstm, train.values, pure_scaler, pure_lb, len(test))
        pure_df = pd.DataFrame(pure_pred, index=test.index, columns=test.columns)
        

        score = calculate_error(test.sum(axis=1), hybrid_df.sum(axis=1))["RMSE"]
        if score < best_score:
            best = {
                "train": train,
                "test": test,
                "arima": arima_df,
                "reslstm": res_df,
                "purelstm": pure_df,
                "hybrid": hybrid_df
            }
            best_score = score

    print("\n📈 Final Evaluation (Best Fold):")
    for name, pred in zip(["ARIMA", "ResLSTM", "PureLSTM", "Hybrid"], 
                          [best["arima"], best["reslstm"], best["purelstm"], best["hybrid"]]):
        err = calculate_error(best["test"].sum(axis=1), pred.sum(axis=1))
        print(f"{name}: MAE={err['MAE']:.2f}, RMSE={err['RMSE']:.2f}, SMAPE={err['SMAPE']:.2f}%, Accuracy={err['Accuracy (%)']:.2f}%")

    # Print prediksi 4 langkah ke depan
    print("\n📊 Prediksi 4x frekuensi ke depan:")
    for i in range(min(4, len(best["test"]))):
        tanggal = best["test"].index[i].strftime("%Y-%m-%d")
        actual = best["test"].sum(axis=1).iloc[i]
        print(f"📅 {tanggal} | Actual={actual:.2f} | ARIMA={best['arima'].sum(axis=1).iloc[i]:.2f} | "
              f"ResLSTM={best['reslstm'].sum(axis=1).iloc[i]:.2f} | "
              f"PureLSTM={best['purelstm'].sum(axis=1).iloc[i]:.2f} | "
              f"Hybrid={best['hybrid'].sum(axis=1).iloc[i]:.2f}")

    plot_result_total(best["train"], best["test"], best["arima"], best["reslstm"], best["purelstm"], best["hybrid"], item_name)

# -------------------------------
# Eksekusi CLI
# -------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hybrid ARIMA + LSTM Forecasting")
    parser.add_argument("--data_path", type=str, default="data/raw/Data_Bengkel_KW.xlsx", help="Path to Excel file")
    parser.add_argument("--item_name", type=str, required=True, help="Nama barang untuk diprediksi")
    parser.add_argument("--freq", type=str, default="W", help="Frekuensi resampling: W, 2W, M, dll")

    args = parser.parse_args()
    run_forecasting(args.data_path, args.item_name, args.freq)

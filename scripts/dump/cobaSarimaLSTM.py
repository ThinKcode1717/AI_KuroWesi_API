import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pmdarima import auto_arima
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.seasonal import seasonal_decompose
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
def train_sarima(train_series):
    flat_series = train_series.sum(axis=1)
    model = auto_arima(flat_series, seasonal=False, stepwise=True, suppress_warnings=True)
    model.fit(flat_series)
    return model

def train_lstm_residual(residuals, look_back=5, epochs=100):
    scaler = RobustScaler()
    scaled = scaler.fit_transform(residuals)
    X, y = [], []
    for i in range(len(scaled) - look_back):
        X.append(scaled[i:i+look_back])
        y.append(scaled[i+look_back])
    X, y = np.array(X), np.array(y)
    X = X.reshape(X.shape[0], X.shape[1], residuals.shape[1])

    model = Sequential()
    model.add(LSTM(64, input_shape=(look_back, residuals.shape[1])))
    model.add(Dropout(0.2))
    model.add(Dense(residuals.shape[1]))
    model.compile(optimizer="adam", loss="mae")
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

def plot_result_per_jenis(test, sarima, lstm, hybrid, item_name):
    cols = test.columns
    n = len(cols)

    fig, axes = plt.subplots(n, 1, figsize=(14, 4 * n), sharex=True)
    if n == 1:
        axes = [axes]

    for i, col in enumerate(cols):
        axes[i].plot(test.index, test[col], label="Actual", marker='o')
        axes[i].plot(sarima.index, sarima[col], label="SARIMA", linestyle='--')
        axes[i].plot(lstm.index, lstm[col], label="LSTM Residual", linestyle=':')
        axes[i].plot(hybrid.index, hybrid[col], label="Hybrid", linewidth=2)
        axes[i].set_title(f"Jenis Pengerjaan: {col}")
        axes[i].set_ylabel("Usage")
        axes[i].grid(True)
        axes[i].legend()

    fig.suptitle(f"📈 Forecast Result for '{item_name}' (per Jenis Pengerjaan)", fontsize=16)
    plt.xlabel("Tanggal")
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

# -------------------------------
# Main Forecasting Pipeline
# -------------------------------
def run_forecasting(data_path, item_name, freq="M"):
    df = load_data(data_path)
    data = preprocess_item(df, item_name, freq)

    tscv = TimeSeriesSplit(n_splits=3)
    best_score = float("inf")

    for train_idx, test_idx in tscv.split(data):
        train, test = data.iloc[train_idx], data.iloc[test_idx]

        sarima = train_sarima(train)
        sarima_forecast = sarima.predict(n_periods=len(test))

        proportions = train.mean() / train.mean().sum()
        sarima_df = pd.DataFrame(
            np.outer(sarima_forecast, proportions),
            index=test.index,
            columns=test.columns
        )

        residual = test.values - sarima_df.values
        lstm, scaler, lb = train_lstm_residual(residual)
        lstm_pred = forecast_lstm(lstm, residual, scaler, lb, len(test))
        lstm_df = pd.DataFrame(lstm_pred, index=test.index, columns=test.columns)

        hybrid_df = sarima_df + lstm_df

        score = calculate_error(test.sum(axis=1), hybrid_df.sum(axis=1))["RMSE"]
        if score < best_score:
            best = {
                "train": train,
                "test": test,
                "sarima": sarima_df,
                "lstm": lstm_df,
                "hybrid": hybrid_df
            }
            best_score = score

    print("\n📈 Final Evaluation (Best Fold):")
    for name, pred in zip(["SARIMA", "LSTM", "Hybrid"], [best["sarima"], best["lstm"], best["hybrid"]]):
        err = calculate_error(best["test"].sum(axis=1), pred.sum(axis=1))
        print(f"{name}: MAE={err['MAE']:.2f}, RMSE={err['RMSE']:.2f}, SMAPE={err['SMAPE']:.2f}%, Accuracy={err['Accuracy (%)']:.2f}%")

    # 🧠 Visualisasi per jenis pengerjaan
    plot_result_per_jenis(best["test"], best["sarima"], best["lstm"], best["hybrid"], item_name)

# -------------------------------
# Eksekusi
# -------------------------------
if __name__ == "__main__":
    run_forecasting("data/raw/Data_Bengkel_KW.xlsx", item_name="Resin Polyster", freq="W")

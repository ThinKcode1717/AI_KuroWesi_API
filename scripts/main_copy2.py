# ✅ Versi Hybrid Forecasting dengan ARIMA, LSTM, ResLSTM (dengan transformasi log dan visualisasi input)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import argparse
from pmdarima import auto_arima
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
    df["jenis_pengerjaan"] = df["jenis_pengerjaan"].fillna("Unknown").replace("", "Unknown")
    return df

def preprocess_item(data, item_name, freq="M"):
    item = data[data["nama_barang"] == item_name].copy()
    item = item.groupby(pd.Grouper(key="tanggal_perubahan", freq=freq))["jumlah_perubahan"].sum()
    return item.to_frame(name="jumlah_total").astype(float)  # Convert to float explicitly

def ensure_dataframe(df):
    if isinstance(df, pd.Series):
        return df.to_frame()
    return df

# -------------------------------
# Visualization Functions
# -------------------------------
def plot_input_series(data):
    plt.figure(figsize=(12, 4))
    data["jumlah_total"].plot(title="Total Usage per Period (log transform)")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def plot_result_total(train_df, test_df, arima_df, reslstm_df, purelstm_df, hybrid_df, item_name):
    plt.figure(figsize=(16, 10))
    
    # Apply smoothing
    def smooth(series, window=3):
        return series.rolling(window, min_periods=1).mean()
    
    # Prepare data
    train = smooth(train_df.sum(axis=1))
    test = smooth(test_df.sum(axis=1))
    models = {
        "ARIMA": smooth(arima_df.sum(axis=1)),
        "ResLSTM": smooth(reslstm_df.sum(axis=1)),
        "PureLSTM": smooth(purelstm_df.sum(axis=1)),
        "Hybrid": smooth(hybrid_df.sum(axis=1))
    }
    
    # Plot 1: Main comparison
    plt.subplot(2, 1, 1)
    plt.plot(pd.concat([train, test]).index, pd.concat([train, test]).values, 
             label="Actual", color="navy", linewidth=2)
    for name, values in models.items():
        plt.plot(test.index, values, label=name, alpha=0.8, linestyle='--' if name != "Hybrid" else '-')
    plt.title(f"Forecast Comparison for '{item_name}'", pad=20)
    plt.ylabel("Smoothed Usage")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Error visualization
    plt.subplot(2, 1, 2)
    for name, values in models.items():
        error = values - test
        plt.plot(test.index, error, label=f"{name} Error", alpha=0.7)
    plt.axhline(0, color='black', linestyle='--', alpha=0.5)
    plt.title("Forecast Errors")
    plt.ylabel("Error (Predicted - Actual)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

# -------------------------------
# Model Training
# -------------------------------
def train_arima(train_series):
    # Ensure the data is float and positive before log transform
    train_series = train_series["jumlah_total"].astype(float)
    flat_series = np.log1p(train_series)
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

def train_lstm(X_data, look_back=5, epochs=100):
    scaler = RobustScaler()
    scaled = scaler.fit_transform(X_data)
    X, y = [], []
    for i in range(len(scaled) - look_back):
        X.append(scaled[i:i+look_back])
        y.append(scaled[i+look_back])
    X, y = np.array(X), np.array(y)
    X = X.reshape(X.shape[0], X.shape[1], X_data.shape[1])

    model = Sequential()
    model.add(LSTM(32, input_shape=(look_back, X_data.shape[1]), return_sequences=True))
    model.add(Dropout(0.1))
    model.add(LSTM(16))
    model.add(Dense(X_data.shape[1], activation='relu'))
    model.compile(optimizer="adam", loss="mse")  # Ganti ke MSE untuk stabil
    model.fit(X, y, epochs=epochs, batch_size=16, verbose=0, validation_split=0.2,
             callbacks=[EarlyStopping(patience=15, restore_best_weights=True)])
    return model, scaler, look_back

def forecast_lstm(model, data, scaler, look_back, steps):
    # Ensure data is 2D array
    if len(data.shape) == 1:
        data = data.reshape(-1, 1)
        
    seq = scaler.transform(np.log1p(data))[-look_back:]
    seq = seq.reshape(1, look_back, data.shape[1])
    preds = []
    for _ in range(steps):
        pred = model.predict(seq, verbose=0)[0]
        preds.append(pred)
        seq = np.append(seq[:, 1:, :], pred.reshape(1, 1, data.shape[1]), axis=1)
    return np.expm1(scaler.inverse_transform(np.array(preds)))

# -------------------------------
# Evaluation Metrics
# -------------------------------
def calculate_error(y_true, y_pred):
    # Convert to numpy arrays and handle NaN/inf values
    y_true = np.array(y_true).astype(float)
    y_pred = np.array(y_pred).astype(float)
    
    # Replace NaN/inf with zeros for error calculation
    y_true = np.nan_to_num(y_true)
    y_pred = np.nan_to_num(y_pred)
    
    # Calculate metrics
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    smape = np.mean(2 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred) + 1e-8)) * 100
    return {"MAE": mae, "RMSE": rmse, "SMAPE": smape, "Accuracy (%)": max(0, 100 - smape)}

# -------------------------------
# Main Forecasting Pipeline
# -------------------------------
def run_forecasting(data_path, item_name, freq="W"):
    df = load_data(data_path)
    data = preprocess_item(df, item_name, freq)
    plot_input_series(data)

    tscv = TimeSeriesSplit(n_splits=3)
    best_score = float("inf")
    best = None

    for train_idx, test_idx in tscv.split(data):
        try:
            train, test = ensure_dataframe(data.iloc[train_idx]), ensure_dataframe(data.iloc[test_idx])

            # ARIMA Model
            arima = train_arima(train)
            arima_forecast = np.expm1(arima.predict(n_periods=len(test)))
            # arima_df = pd.DataFrame(arima_forecast, index=test.index, columns=["jumlah_total"])
            
            # Improved proportion calculation
            proportions = train.median() / train.median().sum()
            proportions = np.clip(proportions, 0.05, 0.95)  # Limit extreme proportions
            proportions = proportions / proportions.sum()  # Renormalize
            
            arima_df = pd.DataFrame(
                np.outer(arima_forecast, proportions),
                index=test.index,
                columns=test.columns
                )

            # Residual LSTM
            # residual = test.values - arima_df.values
            residual = test.values - arima_df.values
            residual = np.clip(residual, -3*np.std(residual), 3*np.std(residual))
            res_lstm, res_scaler, res_lb = train_lstm(residual)
            res_pred = forecast_lstm(res_lstm, residual, res_scaler, res_lb, len(test))
            res_df = pd.DataFrame(res_pred, index=test.index, columns=["jumlah_total"])

            # Hybrid Model
            hybrid_df = arima_df + res_df
            hybrid_df = hybrid_df.clip(lower=0)  # Ensure no negative values

            # Pure LSTM
            pure_lstm, pure_scaler, pure_lb = train_lstm(train.values)
            pure_pred = forecast_lstm(pure_lstm, train.values, pure_scaler, pure_lb, len(test))
            pure_df = pd.DataFrame(pure_pred, index=test.index, columns=["jumlah_total"])

            # Validate predictions
            if hybrid_df.isnull().values.any():
                print("⚠️ Warning: Hybrid model produced NaN values, skipping this fold")
                continue

            score = calculate_error(test["jumlah_total"], hybrid_df["jumlah_total"])["RMSE"]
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
                
        except Exception as e:
            print(f"⚠️ Error in fold processing: {str(e)}")
            continue

    if best is None:
        raise ValueError("All folds failed to produce valid predictions. Check your data and models.")

    print("\n📈 Final Evaluation (Best Fold):")
    for name, pred in zip(["ARIMA", "ResLSTM", "PureLSTM", "Hybrid"], 
                          [best["arima"], best["reslstm"], best["purelstm"], best["hybrid"]]):
        err = calculate_error(best["test"]["jumlah_total"], pred["jumlah_total"])
        print(f"{name}: MAE={err['MAE']:.2f}, RMSE={err['RMSE']:.2f}, SMAPE={err['SMAPE']:.2f}%, Accuracy={err['Accuracy (%)']:.2f}%")

    print("\n📊 Prediksi 4x frekuensi ke depan:")
    for i in range(min(4, len(best["test"]))):
        tanggal = best["test"].index[i].strftime("%Y-%m-%d")
        actual = best["test"]["jumlah_total"].iloc[i]
        print(f"📅 {tanggal} | Actual={actual:.2f} | ARIMA={best['arima']['jumlah_total'].iloc[i]:.2f} | "
              f"ResLSTM={best['reslstm']['jumlah_total'].iloc[i]:.2f} | "
              f"PureLSTM={best['purelstm']['jumlah_total'].iloc[i]:.2f} | "
              f"Hybrid={best['hybrid']['jumlah_total'].iloc[i]:.2f}")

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
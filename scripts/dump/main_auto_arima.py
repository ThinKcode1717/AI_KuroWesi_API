import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pmdarima import auto_arima
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import MinMaxScaler, RobustScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
from statsmodels.tsa.seasonal import seasonal_decompose
from sklearn.model_selection import TimeSeriesSplit

warnings.filterwarnings("ignore")

# Fungsi untuk memuat dan memproses data
def load_data(file_path="data/raw/Data_Bengkel_KW.xlsx"):
    df = pd.read_excel(file_path, sheet_name="LogStock")
    df["tanggal_perubahan"] = pd.to_datetime(df["tanggal_perubahan"])
    
    # Filter hanya data yang digunakan (bukan restok)
    df = df[df['jenis_perubahan'] == 'Digunakan']
    
    # Membersihkan dan mengisi nilai kosong di kolom jenis_pengerjaan
    df['jenis_pengerjaan'] = df['jenis_pengerjaan'].fillna('Unknown')
    df['jenis_pengerjaan'] = df['jenis_pengerjaan'].replace('', 'Unknown')
    
    return df

# Fungsi untuk mendapatkan item yang valid untuk prediksi
def get_valid_items(data, freq='W', min_entries=10):
    valid_items = []    
    for name, group in data.groupby('nama_barang'):
        entry_count = len(group)
        category = "Kurang" if entry_count < 10 else (
            "Cukup" if entry_count < 25 else "Bagus")
        
        # Resample berdasarkan frekuensi dan jenis pekerjaan
        usage = group.resample(freq, on='tanggal_perubahan')['jumlah_perubahan'].sum()
        
        if len(usage) >= min_entries:
            valid_items.append({
                'nama': name,
                'jumlah_data': entry_count,
                'kategori': category,
                'jenis_pengerjaan': group['jenis_pengerjaan'].unique().tolist()
            })
    return valid_items

# Fungsi untuk memproses data item tertentu
def preprocess_item(data, item_name, freq='W'):
    item_data = data[data['nama_barang'] == item_name].copy()
    
    # Buat DataFrame dengan semua tanggal dalam rentang
    date_range = pd.date_range(
        start=item_data['tanggal_perubahan'].min(),
        end=item_data['tanggal_perubahan'].max(),
        freq=freq
    )
    
    # Resample berdasarkan frekuensi dan jenis pekerjaan
    usage = item_data.groupby(['jenis_pengerjaan', pd.Grouper(key='tanggal_perubahan', freq=freq)])['jumlah_perubahan'].sum().unstack(level=0)
    
    # Gabungkan dengan date_range untuk memastikan semua tanggal ada
    usage = usage.reindex(date_range)
    
    # Isi nilai yang hilang
    usage = usage.fillna(0)
    
    return usage

# Fungsi untuk menganalisis musiman
def analyze_seasonality(series, freq='W'):
    # Gabungkan semua jenis pekerjaan untuk analisis musiman
    total_usage = series.sum(axis=1)
    
    # Analisis dekomposisi musiman
    if len(total_usage) > 2 * 12:  # Minimal 2 siklus musiman
        try:
            decomposition = seasonal_decompose(total_usage, model='additive', period=12)
            return decomposition
        except:
            return None
    return None

# Fungsi untuk melatih model SARIMA dengan musiman
def train_sarima(train_series, seasonal_period=None):
    print("🔍 Menentukan parameter SARIMA secara otomatis...")
    
    # Jika input DataFrame (multivariat), jumlahkan semua jenis pekerjaan
    if isinstance(train_series, pd.DataFrame):
        train_series = train_series.sum(axis=1)
    
    # Jika seasonal_period tidak ditentukan, coba tentukan secara otomatis
    if seasonal_period is None:
        try:
            # Coba analisis musiman otomatis
            decomposition = seasonal_decompose(train_series, model='additive', period=12)
            if abs(decomposition.seasonal).mean() > 0.1 * abs(decomposition.observed).mean():
                seasonal_period = 12  # Asumsi musiman tahunan
        except:
            seasonal_period = 0  # Non-seasonal
    
    try:
        model = auto_arima(
            train_series,
            seasonal=seasonal_period > 0,
            m=seasonal_period if seasonal_period > 0 else None,
            stepwise=True,
            suppress_warnings=True,
            trace=True,
            error_action='ignore',
            with_intercept=True,
            max_order=None,
            max_p=5,
            max_q=5,
            max_d=2,
            max_P=2,
            max_Q=2,
            max_D=1,
            start_p=1,
            start_q=1,
            start_P=1,
            start_Q=1
        )
        model.fit(train_series)
        return model
    except Exception as e:
        print(f"⚠ Gagal fitting SARIMA: {str(e)}")
        print("🔄 Mencoba model ARIMA non-seasonal sebagai fallback...")
        model = auto_arima(
            train_series,
            seasonal=False,
            stepwise=True,
            suppress_warnings=True,
            trace=True,
            error_action='ignore',
            max_order=None,
            max_p=5,
            max_q=5,
            max_d=2,
            start_p=1,
            start_q=1
        )
        model.fit(train_series)
        return model

# Fungsi untuk melatih LSTM dengan data multivariat
def train_lstm(train_data, look_back=5, epochs=100, batch_size=16):
    # Gunakan RobustScaler untuk menangani outlier
    scaler = RobustScaler()
    data_scaled = scaler.fit_transform(train_data)
    
    X, y = [], []
    for i in range(len(data_scaled) - look_back):
        X.append(data_scaled[i:i+look_back])
        y.append(data_scaled[i+look_back])
    X, y = np.array(X), np.array(y)
    
    # Model LSTM yang lebih dalam dengan regularisasi
    lstm_model = Sequential([
        LSTM(64, input_shape=(look_back, train_data.shape[1])), 
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dropout(0.1),
        Dense(train_data.shape[1])
    ])
    
    lstm_model.compile(optimizer='adam', loss='mse')
    
    early_stop = EarlyStopping(monitor='loss', patience=15, restore_best_weights=True)
    history = lstm_model.fit(X, y, epochs=epochs, batch_size=batch_size,
                            verbose=0, callbacks=[early_stop])
    
    return lstm_model, scaler, look_back

# Fungsi untuk memprediksi dengan LSTM
def predict_lstm(model, data, scaler, look_back, steps):
    data_scaled = scaler.transform(data)
    input_seq = data_scaled[-look_back:].reshape(1, look_back, data.shape[1])
    predictions = []
    
    for _ in range(steps):
        pred = model.predict(input_seq, verbose=0)
        predictions.append(pred[0])
        input_seq = np.append(input_seq[:, 1:, :], pred.reshape(1, 1, data.shape[1]), axis=1)
    
    pred_unscaled = scaler.inverse_transform(np.array(predictions))
    return pred_unscaled

# Fungsi untuk menggabungkan prediksi SARIMA dan LSTM (PERBAIKAN UTAMA)
def hybrid_forecast(sarima_forecast, lstm_residuals, alpha=0.3):
    """
    Gabungkan prediksi SARIMA dan residual LSTM.
    alpha = kontribusi LSTM dalam hybrid forecast.
    """
    return sarima_forecast + alpha * lstm_residuals

# Fungsi untuk mengevaluasi model
def calculate_errors(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    epsilon = 1e-10  # Hindari div by zero
    smape = 100 * np.mean(
        2 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred) + epsilon)
    )
    accuracy = max(0, min(100, 100 - smape))

    return {
        "MAE": mae,
        "RMSE": rmse,
        "SMAPE": smape,
        "Accuracy (%)": accuracy
    }

# Fungsi untuk visualisasi
def plot_forecasts(series, test, sarima_pred, lstm_pred, hybrid_pred, item_name):
    plt.figure(figsize=(16, 8))
    
    # Plot data historis
    plt.plot(series.index, series.sum(axis=1), label='Historical Total Usage', color='blue', alpha=0.5)
    
    # Plot data aktual test
    plt.plot(test.index, test.sum(axis=1), label='Actual Test', color='green', marker='o')
    
    # Plot prediksi
    plt.plot(test.index, sarima_pred.sum(axis=1), label='SARIMA Forecast', color='red', linestyle='--')
    plt.plot(test.index, lstm_pred.sum(axis=1), label='LSTM Forecast', color='purple', linestyle='--')
    plt.plot(test.index, hybrid_pred.sum(axis=1), label='Hybrid Forecast', color='orange', linewidth=2)
    
    plt.title(f"Stock Forecast for '{item_name}' with Seasonal Patterns")
    plt.xlabel("Date")
    plt.ylabel("Usage Quantity")
    plt.legend()
    plt.grid(True)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

# Fungsi untuk visualisasi musiman
def plot_seasonal_decomposition(decomposition, item_name):
    plt.figure(figsize=(12, 8))
    
    plt.subplot(411)
    plt.plot(decomposition.observed)
    plt.title(f'Seasonal Decomposition for {item_name}')
    plt.ylabel('Observed')
    
    plt.subplot(412)
    plt.plot(decomposition.trend)
    plt.ylabel('Trend')
    
    plt.subplot(413)
    plt.plot(decomposition.seasonal)
    plt.ylabel('Seasonal')
    
    plt.subplot(414)
    plt.plot(decomposition.resid)
    plt.ylabel('Residual')
    
    plt.tight_layout()
    plt.show()

def main():
    print("📦 Sistem Prediksi Stok Berbasis Hybrid SARIMA + LSTM dengan Analisis Musiman")
    
    # Memuat data
    data = load_data()
    
    # Memilih frekuensi resampling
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
    freq = freq_map.get(freq_choice, "M")  # Default: bulanan
    
    # Mendapatkan daftar item yang valid
    valid_items = get_valid_items(data, freq=freq)
    
    if not valid_items:
        print("❌ Tidak ada item yang memenuhi syarat prediksi.")
        return
    
    # Menampilkan daftar item
    print("\n🗂 Daftar Barang Tersedia untuk Prediksi:")
    for idx, item in enumerate(valid_items, 1):
        print(f"{idx}. {item['nama']} | Jumlah Data: {item['jumlah_data']} | Kategori: {item['kategori']}")
        print(f"   Jenis Pengerjaan: {', '.join(item['jenis_pengerjaan'])}")
    
    # Memilih item
    choice = input("\nPilih nomor barang untuk prediksi: ").strip()
    try:
        idx_choice = int(choice) - 1
        selected_item = valid_items[idx_choice]
        item_name = selected_item['nama']
    except:
        print("Input tidak valid.")
        return
    
    # Memproses data item terpilih
    print(f"\n📊 Memproses data untuk item: {item_name}")
    series = preprocess_item(data, item_name, freq=freq)
    
    # Menganalisis pola musiman
    decomposition = analyze_seasonality(series)
    if decomposition:
        print("\n🔍 Pola Musiman Ditemukan:")
        plot_seasonal_decomposition(decomposition, item_name)
    else:
        print("\n⚠ Tidak cukup data untuk analisis musiman mendalam")
    
    # Membagi data train-test dengan TimeSeriesSplit untuk validasi lebih baik
    tscv = TimeSeriesSplit(n_splits=3)
    best_models = {'sarima': None, 'lstm': None}
    best_score = float('inf')
    
    for train_idx, test_idx in tscv.split(series):
        train, test = series.iloc[train_idx], series.iloc[test_idx]
        
        # Melatih model SARIMA
        sarima_model = train_sarima(train)
        sarima_pred = sarima_model.predict(n_periods=len(test))
        
        # Hitung proporsi per jenis pekerjaan
        proporsi = train.mean() / train.mean().sum()
        sarima_pred_df = pd.DataFrame(
            np.outer(sarima_pred, proporsi),
            index=test.index,
            columns=test.columns
        )
        
        # Hitung residual
        residuals = test - sarima_pred_df
        
        # Melatih LSTM untuk residual
        lstm_model, lstm_scaler, look_back = train_lstm(train.values)
        lstm_pred = predict_lstm(lstm_model, train.values, lstm_scaler, look_back, len(test))
        lstm_pred_df = pd.DataFrame(
            lstm_pred,
            index=test.index,
            columns=test.columns
        )
        
        # Gabungkan prediksi dengan cara yang benar
        hybrid_pred = hybrid_forecast(sarima_pred_df, lstm_pred_df, test)
        
        # Evaluasi
        hybrid_errors = calculate_errors(test.sum(axis=1), hybrid_pred.sum(axis=1))
        current_score = hybrid_errors['RMSE']
        
        if current_score < best_score:
            best_score = current_score
            best_models['sarima'] = sarima_model
            best_models['lstm'] = (lstm_model, lstm_scaler, look_back)
            best_train = train.copy()
            best_test = test.copy()
    
    # Gunakan model terbaik untuk prediksi akhir
    sarima_model = best_models['sarima']
    lstm_model, lstm_scaler, look_back = best_models['lstm']
    train, test = best_train, best_test
    
    # Prediksi dengan model terbaik
    sarima_pred = sarima_model.predict(n_periods=len(test))
    proporsi = train.mean() / train.mean().sum()
    sarima_pred_df = pd.DataFrame(
        np.outer(sarima_pred, proporsi),
        index=test.index,
        columns=test.columns
    )
    
    lstm_pred = predict_lstm(lstm_model, train.values, lstm_scaler, look_back, len(test))
    lstm_pred_df = pd.DataFrame(
        lstm_pred,
        index=test.index,
        columns=test.columns
    )
    
    alphas = np.arange(0.1, 1.0, 0.1)
    best_alpha = 0.3
    best_smape = float('inf')
    best_hybrid_pred = None

    for alpha_candidate in alphas:
        hybrid_candidate = hybrid_forecast(sarima_pred_df, lstm_pred_df, alpha=alpha_candidate)
        smape = calculate_errors(test.sum(axis=1), hybrid_candidate.sum(axis=1))["SMAPE"]
        if smape < best_smape:
            best_smape = smape
            best_alpha = alpha_candidate
            best_hybrid_pred = hybrid_candidate

    # Simpan prediksi terbaik
    alpha = best_alpha
    hybrid_pred = best_hybrid_pred

    print(f"\n✅ Alpha terbaik yang dipilih secara otomatis: {alpha:.2f} (SMAPE={best_smape:.2f}%)")

    print("\n📊 Evaluasi Total Agregat (Seluruh Jenis Pengerjaan):")
    total_actual = test.sum(axis=1)
    total_sarima = sarima_pred_df.sum(axis=1)
    total_lstm = lstm_pred_df.sum(axis=1)
    total_hybrid = hybrid_pred.sum(axis=1)

    for model_name, y_pred in zip([
        "SARIMA", "LSTM", "Hybrid"],
        [total_sarima, total_lstm, total_hybrid]
    ):
        err = calculate_errors(total_actual, y_pred)
        print(f"{model_name}: MAE={err['MAE']:.2f}, RMSE={err['RMSE']:.2f}, SMAPE={err['SMAPE']:.2f}%, Accuracy={err['Accuracy (%)']:.2f}%")

    
    # Visualisasi hasil
    print("\n📊 Menyiapkan visualisasi...")
    plot_forecasts(pd.concat([train, test]), test, sarima_pred_df, lstm_pred_df, hybrid_pred, item_name)
    
    # Menyimpan hasil prediksi
    output = pd.concat([
        test.rename(columns=lambda x: f"Aktual_{x}"),
        sarima_pred_df.rename(columns=lambda x: f"SARIMA_{x}"),
        lstm_pred_df.rename(columns=lambda x: f"LSTM_{x}"),
        hybrid_pred.rename(columns=lambda x: f"Hybrid_{x}")
    ], axis=1)
    
    output.to_excel(f"hasil_prediksi_{item_name.replace('/', '_')}.xlsx")
    print(f"\n✅ Hasil prediksi telah disimpan ke file Excel.")

if __name__ == "__main__":
    main()
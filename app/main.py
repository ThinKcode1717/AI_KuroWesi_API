from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import pandas as pd
import numpy as np
from pmdarima import auto_arima
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import warnings
import os
import logging
from datetime import datetime
from dotenv import load_dotenv
import psycopg2 

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

warnings.filterwarnings("ignore")

app = FastAPI(title="Hybrid Forecasting API",
             description="API for ARIMA-LSTM Hybrid Forecasting",
             version="1.0.0")

# Database configuration
DB_CONFIG = {
    'host': os.getenv('DB_HOST'),
    'port': os.getenv('DB_PORT'),
    'database': os.getenv('DB_NAME'),
    'user': os.getenv('DB_USER'),
    'password': os.getenv('DB_PASSWORD')
}

# Setup CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def get_db_connection():
    """Membuat koneksi ke database"""
    try:
        if os.getenv('DB_TYPE') == 'postgres':
            conn = psycopg2.connect(**DB_CONFIG)
        # Tambahkan tipe database lain jika diperlukan
        else:
            raise ValueError("DB_TYPE not supported")
        return conn
    except Exception as e:
        logger.error(f"Database connection failed: {str(e)}")
        raise

# Model untuk request
class ForecastRequest(BaseModel):
    item_name: str
    freq: str = "W"
    periods: int = 4
    history_points: int = 10
    forecast_start: Optional[str] = None

class ForecastResponse(BaseModel):
    status: str
    item_name: str
    forecast: list[dict]
    metrics: dict
    last_updated: str


def load_data():
    """Load data langsung dari database"""
    try:
        conn = get_db_connection()
        # Query yang diperbaiki - sesuaikan dengan struktur database sebenarnya
        query = """
        SELECT ls.id_log_stok,
               di.nama_item,
               ls.jenis_perubahan,
               ls.jumlah_perubahan,
               ls.jenis_pengerjaan,
               ls.tanggal_perubahan
        FROM log_stock ls
        JOIN item i ON ls.id_item = i.id_item
        JOIN detail_item di ON i.id_item = di.id_item
        WHERE ls.jenis_perubahan = 0
        """
        df = pd.read_sql(query, conn)
        conn.close()
        
        # Preprocessing
        df["tanggal_perubahan"] = pd.to_datetime(df["tanggal_perubahan"])
        df["jenis_pengerjaan"] = df["jenis_pengerjaan"].fillna("Unknown").replace("", "Unknown")
        
        logger.info(f"Data loaded from DB. Rows: {len(df)}")
        logger.debug(f"Sample data:\n{df.head()}")
        return df
        
    except Exception as e:
        logger.error(f"Error loading data from DB: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")

def preprocess_item(data, item_name, freq="M", forecast_start=None):
    """Preprocess data for specific item with optional cutoff date"""
    try:
        item = data[data["nama_item"] == item_name].copy()
        
        # Apply cutoff date if specified
        if forecast_start:
            forecast_start = pd.to_datetime(forecast_start)
            item = item[item["tanggal_perubahan"] <= forecast_start]
        
        usage = item.groupby(["jenis_pengerjaan", pd.Grouper(key="tanggal_perubahan", freq=freq)])
        usage = usage["jumlah_perubahan"].sum().unstack(level=0).fillna(0)
        return usage
    except Exception as e:
        logger.error(f"Error preprocessing item {item_name}: {str(e)}")
        raise

def train_arima(train_series):
    """Train ARIMA model - MATCHING ORIGINAL IMPLEMENTATION"""
    try:
        flat_series = train_series.sum(axis=1)
        model = auto_arima(flat_series,
                          seasonal=False,  # Match original
                          stepwise=True,
                          suppress_warnings=True,
                          error_action='ignore',
                          trace=False)
        model.fit(flat_series)
        return model
    except Exception as e:
        logger.error(f"ARIMA training failed: {str(e)}")
        raise

def train_lstm(X_data, look_back=5, epochs=100):
    """Train LSTM model - MATCHING ORIGINAL IMPLEMENTATION"""
    try:
        scaler = RobustScaler()
        scaled = scaler.fit_transform(X_data)
        
        X, y = [], []
        for i in range(len(scaled) - look_back):
            X.append(scaled[i:i+look_back])
            y.append(scaled[i+look_back])
        
        X, y = np.array(X), np.array(y)
        X = X.reshape(X.shape[0], X.shape[1], X_data.shape[1])

        model = Sequential([
            LSTM(64, input_shape=(look_back, X_data.shape[1])),
            Dropout(0.2),
            Dense(X_data.shape[1])
        ])
        
        model.compile(optimizer="adam", loss="mae")  # Using MAE like original
        model.fit(X, y, 
                 epochs=epochs, 
                 verbose=0, 
                 validation_split=0.2,
                 callbacks=[EarlyStopping(patience=10, restore_best_weights=True)])
        
        return model, scaler, look_back
    except Exception as e:
        logger.error(f"LSTM training failed: {str(e)}")
        raise

def forecast_lstm(model, data, scaler, look_back, steps):
    """Generate LSTM forecasts - MATCHING ORIGINAL"""
    try:
        seq = scaler.transform(data)[-look_back:]
        seq = seq.reshape(1, look_back, data.shape[1])
        preds = []
        for _ in range(steps):
            pred = model.predict(seq, verbose=0)[0]
            preds.append(pred)
            seq = np.append(seq[:, 1:, :], pred.reshape(1, 1, data.shape[1]), axis=1)
        return scaler.inverse_transform(np.array(preds))
    except Exception as e:
        logger.error(f"LSTM forecasting failed: {str(e)}")
        raise

def calculate_metrics(y_true, y_pred):
    try:
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        smape = np.mean(2 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred) + 1e-8)) * 100
        accuracy = max(0, 100 - smape)
        
        return {
            "Accuracy (%)": round(accuracy, 2),
            "RMSE": round(rmse, 2),
            "MAE": round(mae, 2),
            "SMAPE": round(smape, 2)
        }
    except Exception as e:
        logger.error(f"Metric calculation failed: {str(e)}")
        return {
            "Accuracy (%)": 0,
            "RMSE": 0,
            "MAE": 0,
            "SMAPE": 0
        }


@app.post("/forecast", response_model=dict)
async def get_forecast(request: ForecastRequest):
    """Endpoint for generating forecasts with customizable start date"""
    try:
        logger.info(f"Forecast request received for {request.item_name} starting at {request.forecast_start}")
        
        df = load_data()

        # Validasi data
        if df.empty:
            raise HTTPException(status_code=400, detail="Data kosong setelah preprocessing")
        
        # Pastikan data di-sort berdasarkan tanggal
        df = df.sort_values("tanggal_perubahan")
        
        # Preprocess with optional cutoff date
        data = preprocess_item(df, request.item_name, request.freq, request.forecast_start)
        
        # Pastikan data time series di-sort
        data = data.sort_index()

        # Validate we have data after preprocessing
        if data.empty:
            raise HTTPException(
                status_code=400,
                detail=f"No data available for {request.item_name} after {request.forecast_start or 'the beginning'}"
            )

        # Time series split - matching original
        tscv = TimeSeriesSplit(n_splits=3)
        best_score = float("inf")
        best = None
        
        for train_idx, test_idx in tscv.split(data):
            train, test = data.iloc[train_idx], data.iloc[test_idx]
            test_series = test.sum(axis=1)  # Target series for evaluation

            # ARIMA - original implementation
            arima = train_arima(train)
            arima_forecast = arima.predict(n_periods=len(test))

            proportions = train.mean() / train.mean().sum()
            arima_df = pd.DataFrame(
                np.outer(arima_forecast, proportions),
                index=test.index,
                columns=test.columns
            )
            arima_metrics = calculate_metrics(test_series, arima_df.sum(axis=1))

            # ResLSTM - original implementation
            residual = test.values - arima_df.values
            res_lstm, res_scaler, res_lb = train_lstm(residual)
            res_pred = forecast_lstm(res_lstm, residual, res_scaler, res_lb, len(test))
            res_df = pd.DataFrame(res_pred, index=test.index, columns=test.columns)

            # Hybrid - original implementation (direct sum)
            hybrid_df = arima_df + res_df
            hybrid_metrics = calculate_metrics(test_series, hybrid_df.sum(axis=1))

            # Pure LSTM - original implementation
            pure_lstm, pure_scaler, pure_lb = train_lstm(train.values)
            pure_pred = forecast_lstm(pure_lstm, train.values, pure_scaler, pure_lb, len(test))
            pure_df = pd.DataFrame(pure_pred, index=test.index, columns=test.columns)
            lstm_metrics = calculate_metrics(test_series, pure_df.sum(axis=1))

            score = hybrid_metrics["RMSE"]
            
            if score < best_score:
                best = {
                    "train": train,
                    "test": test,
                    "arima": arima_df,
                    "arima_metrics": arima_metrics,
                    "reslstm": res_lstm,
                    "reslstm_scaler": res_scaler,
                    "reslstm_lb": res_lb,
                    "purelstm": pure_lstm,
                    "lstm_metrics": lstm_metrics,
                    "hybrid_metrics": hybrid_metrics
                }
                best_score = score
        
        if best is None:
            raise ValueError("All cross-validation folds failed")
        
        # FINAL forecast model training
        final_arima = train_arima(data)
        final_forecast_arima = final_arima.predict(n_periods=request.periods)

        proportions = data.mean() / data.mean().sum()
        
        # Generate forecast dates based on last historical data point
        last_date = data.index[-1]
        forecast_dates = pd.date_range(
            start=last_date + pd.Timedelta(days=1),
            periods=request.periods,
            freq=request.freq
        )
        
        actual_during_forecast = pd.DataFrame()
        try:
            actual_during_forecast = preprocess_item(
                df[(df["nama_item"] == request.item_name) & 
                (df["tanggal_perubahan"] > last_date)],
                request.item_name,
                request.freq
            )
        except Exception as e:
            logger.warning(f"Error preparing actual during forecast data: {str(e)}")
            actual_during_forecast = pd.DataFrame()

        # Validate forecast dates were created
        if forecast_dates.empty:
            raise HTTPException(
                status_code=400,
                detail="Could not generate forecast dates. Check your frequency and periods parameters."
            )

        final_arima_df = pd.DataFrame(
            np.outer(final_forecast_arima, proportions),
            index=forecast_dates,
            columns=data.columns
        )

        # Pure LSTM (final full training)
        pure_lstm_final, pure_scaler_final, pure_lb_final = train_lstm(data.values)
        pure_pred_final = forecast_lstm(pure_lstm_final, data.values, pure_scaler_final, pure_lb_final, request.periods)
        pure_df_final = pd.DataFrame(
            pure_pred_final,
            index=forecast_dates,
            columns=data.columns
        )

        # Hybrid = ARIMA + ResLSTM
        res_lstm_final = best["reslstm"]
        res_scaler_final = best["reslstm_scaler"]
        res_lb_final = best["reslstm_lb"]
        last_residual = (best["test"].values - best["arima"].values)
        res_pred_future = forecast_lstm(
            res_lstm_final, last_residual, res_scaler_final, res_lb_final, request.periods
        )
        res_df_final = pd.DataFrame(
            res_pred_future,
            index=forecast_dates,
            columns=data.columns
        )
        hybrid_final_df = final_arima_df + res_df_final

        # Prepare response
        history_series = data.sum(axis=1)
        history_to_show = history_series.iloc[-min(request.history_points, len(history_series)):]
        
        
        # Hitung total actual data setelah forecast start
        raw_after_forecast = df[
            (df["nama_item"] == request.item_name) & 
            (df["tanggal_perubahan"] > last_date)
        ]
        total_actual_after = raw_after_forecast["jumlah_perubahan"].sum()
        
        # Hitung adjustment factor jika ada data aktual
        adjustment_factor = 1.0
        if total_actual_after > 0:
            total_forecast_values = hybrid_final_df.sum().sum()
            adjustment_factor = total_actual_after / (total_forecast_values / (request.periods / request.periods))
            
            # Adjust forecast values
            final_arima_df = final_arima_df * adjustment_factor
            pure_df_final = pure_df_final * adjustment_factor
            hybrid_final_df = hybrid_final_df * adjustment_factor

        # Prepare actual data during forecast period
        actual_during_forecast = []
        if total_actual_after > 0:
            # Distribusikan actual data secara merata
            avg_actual = total_actual_after / request.periods
            actual_during_forecast = [avg_actual] * request.periods
        else:
            actual_during_forecast = [None] * request.periods

        return {
            "status": "success",
            "item_name": request.item_name,
            "forecast_start": request.forecast_start or data.index[-1].strftime('%Y-%m-%d'),
            "history": [
                {
                    "date": date.strftime("%Y-%m-%d"),
                    "value": float(value)
                } for date, value in history_to_show.items()
            ],
            "actual_during_forecast": [
                {
                    "date": date.strftime("%Y-%m-%d"),
                    "value": value if value is None else float(value)
                } for date, value in zip(forecast_dates, actual_during_forecast)
            ],
            "forecast_arima": [
                {
                    "date": date.strftime("%Y-%m-%d"),
                    "value": float(value)
                } for date, value in zip(forecast_dates, final_arima_df.sum(axis=1))
            ],
            "forecast_lstm": [
                {
                    "date": date.strftime("%Y-%m-%d"),
                    "value": float(value)
                } for date, value in zip(forecast_dates, pure_df_final.sum(axis=1))
            ],
            "forecast_hybrid": [
                {
                    "date": date.strftime("%Y-%m-%d"),
                    "value": float(value)
                } for date, value in zip(forecast_dates, hybrid_final_df.sum(axis=1))
            ],
            "metrics": {
                "hybrid": best["hybrid_metrics"],
                "arima": best["arima_metrics"],
                "lstm": best["lstm_metrics"]
            },
            "metrics_chart_data_percent": {
        "labels": ["Accuracy (%)", "SMAPE"],
        "hybrid": [
            best["hybrid_metrics"]["Accuracy (%)"],
            best["hybrid_metrics"]["SMAPE"]
        ],
        "arima": [
            best["arima_metrics"]["Accuracy (%)"],
            best["arima_metrics"]["SMAPE"]
        ],
        "lstm": [
            best["lstm_metrics"]["Accuracy (%)"],
            best["lstm_metrics"]["SMAPE"]
        ]
        },
        "metrics_chart_data_decimal": {
            "labels": ["RMSE", "MAE"],
            "hybrid": [
                best["hybrid_metrics"]["RMSE"],
                best["hybrid_metrics"]["MAE"]
            ],
            "arima": [
                best["arima_metrics"]["RMSE"],
                best["arima_metrics"]["MAE"]
            ],
            "lstm": [
                best["lstm_metrics"]["RMSE"],
                best["lstm_metrics"]["MAE"]
            ]
        },
            "adjustment_factor": adjustment_factor,  # Untuk debugging
            "last_updated": datetime.now().isoformat(),
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Forecast failed: {str(e)}", exc_info=True)
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/items")
async def get_items(min_data_points: int = 3, top_items: int = 5):
    """Endpoint untuk mendapatkan item yang bisa di-forecast"""
    try:
        df = load_data()
        
        # Validasi data
        if len(df) == 0:
            raise HTTPException(
                status_code=404,
                detail="No usage data found in database"
            )
        
        # Hitung jumlah data per item
        item_stats = df.groupby('nama_item').agg(
            total_records=('nama_item', 'size'),
            last_used=('tanggal_perubahan', 'max'),
            first_used=('tanggal_perubahan', 'min'),
            usage_frequency=('tanggal_perubahan', lambda x: x.diff().mean().days if len(x) > 1 else None)
        ).reset_index()
        
        # Tambahkan kolom duration (hari)
        item_stats['duration_days'] = (item_stats['last_used'] - item_stats['first_used']).dt.days
        
        # Filter item dengan minimal data point
        valid_items = item_stats[item_stats['total_records'] >= min_data_points]
        
        # Urutkan berdasarkan jumlah data terbanyak
        valid_items = valid_items.sort_values('total_records', ascending=False)
        
        # Ambil top items
        top_valid_items = valid_items.head(top_items)
        
        return {
            "items": valid_items.apply(lambda row: {
                'name': row['nama_item'],
                'total_records': int(row['total_records']),
                'first_used': row['first_used'].strftime('%Y-%m-%d'),
                'last_used': row['last_used'].strftime('%Y-%m-%d'),
                'duration_days': int(row['duration_days']),
                'meets_minimum': True,
                'usage_frequency_days': round(row['usage_frequency'], 1) if not pd.isna(row['usage_frequency']) else None
            }, axis=1).tolist(),
            "top_items": top_valid_items.apply(lambda row: {
                'name': row['nama_item'],
                'total_records': int(row['total_records']),
                'first_used': row['first_used'].strftime('%Y-%m-%d'),
                'last_used': row['last_used'].strftime('%Y-%m-%d'),
                'duration_days': int(row['duration_days']),
                'usage_frequency_days': round(row['usage_frequency'], 1) if not pd.isna(row['usage_frequency']) else None
            }, axis=1).tolist(),
            "count": len(valid_items),
            "min_data_points": min_data_points,
            "recommended_min": 8
        }
        
    except Exception as e:
        logger.error(f"Error processing items: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Server error: {str(e)}")
    
@app.get("/metrics/compare")
async def compare_metrics(
    current_item: Optional[str] = None,
    min_data_points: int = 50,
    top_items: int = 3
):
    try:
        df = load_data()
        
        # Get item statistics
        item_stats = df.groupby('nama_item').agg(
            total_records=('nama_item', 'size'),
            last_used=('tanggal_perubahan', 'max')
        ).reset_index()
        
        # Filter items that meet minimum data points
        valid_items = item_stats[item_stats['total_records'] >= min_data_points]
        
        if valid_items.empty:
            raise HTTPException(
                status_code=404,
                detail="No items meet the minimum data points requirement"
            )
        
        # Sort by most recent and most records
        valid_items = valid_items.sort_values(
            ['last_used', 'total_records'], 
            ascending=[False, False]
        )
        
        # Ensure current item is included if specified
        if current_item and current_item not in valid_items['nama_item'].values:
            current_item_data = df[df['nama_item'] == current_item]
            if len(current_item_data) >= min_data_points:
                valid_items = pd.concat([
                    pd.DataFrame([{
                        'nama_item': current_item,
                        'total_records': len(current_item_data),
                        'last_used': current_item_data['tanggal_perubahan'].max()
                    }]),
                    valid_items
                ])
        
        # Get top items (including current item if applicable)
        top_items_data = valid_items.head(top_items)
        
        all_metrics = []
        
        for _, row in top_items_data.iterrows():
            item_name = row['nama_item']
            try:
                # Preprocess data
                data = preprocess_item(df, item_name, "W")
                
                if data.empty or len(data) < 10:
                    continue
                
                # Time series split
                tscv = TimeSeriesSplit(n_splits=3)
                metrics = {
                    'hybrid': {'Accuracy (%)': 0, 'RMSE': 0, 'MAE': 0, 'SMAPE': 0},
                    'arima': {'Accuracy (%)': 0, 'RMSE': 0, 'MAE': 0, 'SMAPE': 0},
                    'lstm': {'Accuracy (%)': 0, 'RMSE': 0, 'MAE': 0, 'SMAPE': 0}
                }
                fold_count = 0
                
                for train_idx, test_idx in tscv.split(data):
                    train, test = data.iloc[train_idx], data.iloc[test_idx]
                    test_series = test.sum(axis=1)
                    
                    try:
                        # ARIMA
                        arima = train_arima(train)
                        arima_forecast = arima.predict(n_periods=len(test))
                        
                        proportions = train.mean() / train.mean().sum()
                        arima_df = pd.DataFrame(
                            np.outer(arima_forecast, proportions),
                            index=test.index,
                            columns=test.columns
                        )
                        arima_metrics = calculate_metrics(test_series, arima_df.sum(axis=1))
                        
                        # ResLSTM
                        residual = test.values - arima_df.values
                        res_lstm, res_scaler, res_lb = train_lstm(residual)
                        res_pred = forecast_lstm(res_lstm, residual, res_scaler, res_lb, len(test))
                        res_df = pd.DataFrame(res_pred, index=test.index, columns=test.columns)
                        
                        # Hybrid
                        hybrid_df = arima_df + res_df
                        hybrid_metrics = calculate_metrics(test_series, hybrid_df.sum(axis=1))
                        
                        # Pure LSTM
                        pure_lstm, pure_scaler, pure_lb = train_lstm(train.values)
                        pure_pred = forecast_lstm(pure_lstm, train.values, pure_scaler, pure_lb, len(test))
                        pure_df = pd.DataFrame(pure_pred, index=test.index, columns=test.columns)
                        lstm_metrics = calculate_metrics(test_series, pure_df.sum(axis=1))
                        
                        # Accumulate metrics
                        metrics['hybrid']['Accuracy (%)'] += hybrid_metrics['Accuracy (%)']
                        metrics['hybrid']['RMSE'] += hybrid_metrics['RMSE']
                        metrics['hybrid']['MAE'] += hybrid_metrics['MAE']
                        metrics['hybrid']['SMAPE'] += hybrid_metrics['SMAPE']
                        
                        metrics['arima']['Accuracy (%)'] += arima_metrics['Accuracy (%)']
                        metrics['arima']['RMSE'] += arima_metrics['RMSE']
                        metrics['arima']['MAE'] += arima_metrics['MAE']
                        metrics['arima']['SMAPE'] += arima_metrics['SMAPE']
                        
                        metrics['lstm']['Accuracy (%)'] += lstm_metrics['Accuracy (%)']
                        metrics['lstm']['RMSE'] += lstm_metrics['RMSE']
                        metrics['lstm']['MAE'] += lstm_metrics['MAE']
                        metrics['lstm']['SMAPE'] += lstm_metrics['SMAPE']
                        
                        fold_count += 1
                    except Exception as e:
                        logger.warning(f"Error in fold for item {item_name}: {str(e)}")
                        continue
                
                if fold_count > 0:
                    # Calculate average metrics
                    for model in metrics:
                        for metric in metrics[model]:
                            metrics[model][metric] = round(metrics[model][metric] / fold_count, 2)
                    
                    all_metrics.append({
                        'item_name': item_name,
                        'total_records': int(row['total_records']),
                        'metrics': metrics
                    })
                
            except Exception as e:
                logger.error(f"Error processing item {item_name}: {str(e)}")
                continue
        
        return {
            "status": "success",
            "items": all_metrics,
            "count": len(all_metrics)
        }
        
    except Exception as e:
        logger.error(f"Error in compare_metrics: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
    
@app.get("/items/debug")
async def debug_items():
    """Endpoint khusus untuk debugging data item"""
    try:
        df = load_data()
        
        if len(df) == 0:
            return {"message": "No data found", "sample_data": None}
        
        # Hitung statistik per item
        item_stats = df.groupby('nama_item').agg(
            count=('nama_item', 'size'),
            last_used=('tanggal_perubahan', 'max'),
            jenis_pengerjaan=('jenis_pengerjaan', lambda x: list(x.unique()))
        ).reset_index()

        item_stats['count'] = item_stats['count'].astype(int)

        # Convert to pure Python types
        sample_data = df.head(3).to_dict('records')
        for row in sample_data:
            row['jumlah_perubahan'] = int(row['jumlah_perubahan'])
            row['tanggal_perubahan'] = row['tanggal_perubahan'].strftime('%Y-%m-%d') # supaya serializable

        return {
            "total_records": len(df),
            "unique_items": len(item_stats),
            "sample_data": df.head(3).to_dict('records'),
            "item_stats": sample_data,
            "time_range": {
                "start": df['tanggal_perubahan'].min().strftime('%Y-%m-%d'),
                "end": df['tanggal_perubahan'].max().strftime('%Y-%m-%d')
            }
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat()
    }

@app.get("/test-db-connection")
async def test_db_connection():
    """Endpoint untuk test koneksi database"""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT 1")
        result = cursor.fetchone()
        conn.close()
        return {
            "status": "success",
            "message": "Database connection successful",
            "result": result
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# uvicorn app.main:app --reload --host 0.0.0.0 --port 8001
# source venv/Scripts/activate
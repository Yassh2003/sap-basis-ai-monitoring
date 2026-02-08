import pandas as pd
import numpy as np
import joblib
import xgboost as xgb
from sklearn.model_selection import train_test_split
import json
from datetime import datetime
import os
import sys

# Fix Windows encoding issues
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# ========================================
# CONFIGURATION
# ========================================

MASTER_FILE = "../data/sap_basis_metrics_500.xlsx"
MODEL_FILE = "xgboost_forecasters.pkl"
METADATA_FILE = "training_metadata.json"

LOOKBACK = 12
FORECAST = 12
FEATURES = ["CPU", "Memory", "Disk", "Response_Time", "Busy_WP", "Failed_Jobs"]

# ========================================
# HELPER FUNCTIONS
# ========================================

def load_metadata():
    """Load training metadata with error handling"""
    if os.path.exists(METADATA_FILE):
        try:
            with open(METADATA_FILE, 'r') as f:
                content = f.read().strip()
                
                if not content:
                    print("[WARN] Metadata file is empty, creating new")
                    return create_default_metadata()
                
                return json.loads(content)
        except json.JSONDecodeError as e:
            print(f"[WARN] Corrupted metadata file: {str(e)}")
            print("       Creating backup and starting fresh")
            
            backup_name = f"training_metadata_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            try:
                os.rename(METADATA_FILE, backup_name)
                print(f"       Backup saved: {backup_name}")
            except:
                pass
            
            return create_default_metadata()
        except Exception as e:
            print(f"[WARN] Error reading metadata: {str(e)}")
            return create_default_metadata()
    
    return create_default_metadata()

def create_default_metadata():
    """Create default metadata structure"""
    return {
        "last_training_time": None,
        "last_training_rows": 0,
        "total_trainings": 0,
        "model_accuracy": {}
    }

def save_metadata(metadata):
    """Save training metadata with error handling"""
    try:
        with open(METADATA_FILE, 'w') as f:
            json.dump(metadata, f, indent=2)
        return True
    except Exception as e:
        print(f"[ERROR] Error saving metadata: {str(e)}")
        return False

def should_retrain(current_rows, metadata):
    """Decide if retraining is needed"""
    if metadata["last_training_rows"] == 0:
        return True, "Initial training"
    
    rows_added = current_rows - metadata["last_training_rows"]
    
    if rows_added <= 0:
        return False, "No new data"
    
    percent_increase = (rows_added / metadata["last_training_rows"]) * 100
    
    if rows_added >= 50 and percent_increase >= 10:
        return True, f"Added {rows_added} rows ({percent_increase:.1f}% increase)"
    
    return False, f"Only {rows_added} new rows ({percent_increase:.1f}% increase)"

def create_timeseries_features(df, lookback=12, forecast_horizon=12):
    """Create features from time series data"""
    X_list = []
    y_list = []
    
    for i in range(lookback, len(df) - forecast_horizon):
        row_features = []
        
        for feature in FEATURES:
            row_features.extend(df[feature].iloc[i-lookback:i].values)
            row_features.append(df[feature].iloc[i-lookback:i].mean())
            row_features.append(df[feature].iloc[i-lookback:i].std())
            row_features.append(df[feature].iloc[i-lookback:i].max())
            row_features.append(df[feature].iloc[i-lookback:i].min())
        
        X_list.append(row_features)
        y_list.append(df[FEATURES].iloc[i + forecast_horizon].values)
    
    return np.array(X_list), np.array(y_list)

# ========================================
# MAIN RETRAINING FUNCTION
# ========================================

def retrain_models(force=False):
    """Retrain models if needed"""
    
    print("\n" + "="*60)
    print("AUTO-RETRAIN CHECK")
    print("="*60)
    
    # Load metadata
    metadata = load_metadata()
    
    # Load data
    try:
        df = pd.read_excel(MASTER_FILE)
        current_rows = len(df)
        print(f"[DATA] Current dataset: {current_rows} rows")
    except FileNotFoundError:
        print(f"[ERROR] Data file not found: {MASTER_FILE}")
        return False
    except Exception as e:
        print(f"[ERROR] Error loading data: {str(e)}")
        return False
    
    # Validate minimum data
    if current_rows < (LOOKBACK + FORECAST + 20):
        print(f"[ERROR] Insufficient data for training")
        print(f"        Need at least {LOOKBACK + FORECAST + 20} rows, have {current_rows}")
        return False
    
    # Check if retraining needed
    if not force:
        should_train, reason = should_retrain(current_rows, metadata)
        
        if not should_train:
            print(f"[SKIP] Skipping retrain: {reason}")
            if metadata['last_training_time']:
                print(f"       Last trained: {metadata['last_training_time']}")
                print(f"       Last trained on: {metadata['last_training_rows']} rows")
            return False
        
        print(f"[INFO] Retraining triggered: {reason}")
    else:
        print("[INFO] Force retrain requested")
    
    # ========================================
    # PREPARE DATA
    # ========================================
    
    print("\n[PREP] Preparing training data...")
    
    try:
        X, y = create_timeseries_features(df, lookback=LOOKBACK, forecast_horizon=FORECAST)
    except Exception as e:
        print(f"[ERROR] Error creating features: {str(e)}")
        return False
    
    print(f"       Created {len(X)} sequences")
    print(f"       Input shape: {X.shape}")
    print(f"       Output shape: {y.shape}")
    
    if len(X) < 100:
        print("[ERROR] Insufficient sequences for training (need at least 100)")
        return False
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=False
    )
    
    print(f"       Train: {len(X_train)} sequences")
    print(f"       Test:  {len(X_test)} sequences")
    
    # ========================================
    # TRAIN MODELS
    # ========================================
    
    print("\n[TRAIN] Training models...")
    
    models = {}
    accuracies = {}
    
    for i, metric in enumerate(FEATURES):
        print(f"\n        [{metric}] Training...", end=" ")
        
        try:
            model = xgb.XGBRegressor(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                early_stopping_rounds=20
            )
            
            model.fit(
                X_train, y_train[:, i],
                eval_set=[(X_test, y_test[:, i])],
                verbose=False
            )
            
            models[metric] = model
            
            # Calculate accuracy
            y_pred = model.predict(X_test)
            mae = np.mean(np.abs(y_pred - y_test[:, i]))
            rmse = np.sqrt(np.mean((y_pred - y_test[:, i])**2))
            
            # MAPE calculation
            mape_values = []
            for j in range(len(y_test[:, i])):
                if y_test[j, i] != 0:
                    mape_values.append(abs((y_test[j, i] - y_pred[j]) / y_test[j, i]))
            
            mape = np.mean(mape_values) * 100 if mape_values else 0
            
            accuracies[metric] = {
                "MAE": round(float(mae), 2),
                "RMSE": round(float(rmse), 2),
                "MAPE": round(float(mape), 2)
            }
            
            print(f"OK")
            print(f"                MAE: {mae:.2f}, RMSE: {rmse:.2f}, MAPE: {mape:.2f}%")
            
        except Exception as e:
            print(f"FAILED")
            print(f"                Error: {str(e)}")
            return False
    
    # ========================================
    # SAVE MODELS
    # ========================================
    
    print("\n[SAVE] Saving models...")
    
    try:
        joblib.dump(models, MODEL_FILE)
        print(f"       Models saved: {MODEL_FILE}")
    except Exception as e:
        print(f"[ERROR] Error saving models: {str(e)}")
        return False
    
    # Update metadata
    metadata["last_training_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    metadata["last_training_rows"] = current_rows
    metadata["total_trainings"] += 1
    metadata["model_accuracy"] = accuracies
    
    if save_metadata(metadata):
        print(f"       Metadata saved: {METADATA_FILE}")
    else:
        print(f"[WARN] Metadata save failed (models still work)")
    
    # ========================================
    # SUMMARY
    # ========================================
    
    print("\n" + "="*60)
    print("RETRAINING COMPLETE")
    print("="*60)
    print(f"   Training #{metadata['total_trainings']}")
    print(f"   Dataset size: {current_rows} rows")
    print(f"   Training sequences: {len(X)}")
    print(f"   Time: {metadata['last_training_time']}")
    print("\n   Model Accuracy:")
    for metric, acc in accuracies.items():
        print(f"   {metric:<15} MAE={acc['MAE']:<6.2f} RMSE={acc['RMSE']:<6.2f} MAPE={acc['MAPE']:.1f}%")
    print("="*60 + "\n")
    
    return True

# ========================================
# EXECUTION
# ========================================

if __name__ == "__main__":
    force = "--force" in sys.argv
    
    try:
        success = retrain_models(force=force)
        
        if success:
            print("[SUCCESS] Training completed successfully!")
            sys.exit(0)
        else:
            print("[WARN] Training was skipped or failed")
            sys.exit(1)
            
    except KeyboardInterrupt:
        print("\n\n[STOP] Training interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n[ERROR] Unexpected error: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
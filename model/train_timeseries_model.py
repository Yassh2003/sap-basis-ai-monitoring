import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import MinMaxScaler
import xgboost as xgb
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# ========================================
# 📊 LOAD & PREPARE DATA
# ========================================

df = pd.read_excel("../data/sap_basis_metrics_500.xlsx")

features = ["CPU", "Memory", "Disk", "Response_Time", "Busy_WP", "Failed_Jobs"]

# ========================================
# 🎯 CREATE TIME-SERIES SEQUENCES
# ========================================

def create_timeseries_features(df, lookback=12, forecast_horizon=12):
    """
    Create features from time series data
    lookback = 12 intervals (1 hour history)
    forecast_horizon = 12 intervals (predict 1 hour ahead)
    """
    X_list = []
    y_list = []
    
    for i in range(lookback, len(df) - forecast_horizon):
        # Features: last 12 intervals for each metric
        row_features = []
        
        for feature in features:
            # Last 12 values
            row_features.extend(df[feature].iloc[i-lookback:i].values)
            
            # Add statistical features
            row_features.append(df[feature].iloc[i-lookback:i].mean())  # Mean
            row_features.append(df[feature].iloc[i-lookback:i].std())   # Std
            row_features.append(df[feature].iloc[i-lookback:i].max())   # Max
            row_features.append(df[feature].iloc[i-lookback:i].min())   # Min
        
        X_list.append(row_features)
        
        # Target: values 12 intervals ahead (1 hour)
        y_list.append(df[features].iloc[i + forecast_horizon].values)
    
    return np.array(X_list), np.array(y_list)

LOOKBACK = 12
FORECAST = 12

X, y = create_timeseries_features(df, lookback=LOOKBACK, forecast_horizon=FORECAST)

print(f"✅ Created {len(X)} training sequences")
print(f"   Input shape: {X.shape}")
print(f"   Output shape: {y.shape}")

# ========================================
# 🔀 TRAIN-TEST SPLIT
# ========================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=False
)

# ========================================
# 🧠 TRAIN SEPARATE MODEL FOR EACH METRIC
# ========================================

models = {}
predictions = {}
actuals = {}

for i, metric in enumerate(features):
    print(f"\n🔄 Training model for {metric}...")
    
    # Create model (FIXED VERSION - removed early_stopping_rounds from init)
    model = xgb.XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        early_stopping_rounds=20  # ✅ MOVED HERE
    )
    
    # Train (FIXED - removed early_stopping_rounds from fit)
    model.fit(
        X_train, y_train[:, i],
        eval_set=[(X_test, y_test[:, i])],
        verbose=False
    )
    
    # Save model
    models[metric] = model
    
    # Predictions
    y_pred = model.predict(X_test)
    predictions[metric] = y_pred
    actuals[metric] = y_test[:, i]
    
    # Calculate error
    mae = np.mean(np.abs(y_pred - y_test[:, i]))
    rmse = np.sqrt(np.mean((y_pred - y_test[:, i])**2))
    
    print(f"   ✅ {metric} - MAE: {mae:.2f}, RMSE: {rmse:.2f}")

# ========================================
# 💾 SAVE ALL MODELS
# ========================================

joblib.dump(models, "xgboost_forecasters.pkl")
print("\n✅ All models saved successfully")

# ========================================
# 📊 SAVE FEATURE METADATA
# ========================================

metadata = {
    'lookback': LOOKBACK,
    'forecast_horizon': FORECAST,
    'features': features
}
joblib.dump(metadata, "model_metadata.pkl")

# ========================================
# 📊 PLOT PREDICTIONS vs ACTUAL
# ========================================

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()

for i, metric in enumerate(features):
    # Plot first 50 predictions
    axes[i].plot(actuals[metric][:50], label='Actual', marker='o', markersize=4)
    axes[i].plot(predictions[metric][:50], label='Predicted', marker='x', markersize=4)
    axes[i].set_title(f'{metric} Forecast', fontsize=12, fontweight='bold')
    axes[i].set_xlabel('Test Sample')
    axes[i].set_ylabel(metric)
    axes[i].legend()
    axes[i].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('forecast_results.png', dpi=300, bbox_inches='tight')
print("\n✅ Forecast results saved as forecast_results.png")

# ========================================
# 📊 FEATURE IMPORTANCE
# ========================================

print("\n📊 Feature Importance (Top 10 for CPU prediction):")
cpu_model = models['CPU']
feature_names = []

for feat in features:
    for i in range(LOOKBACK):
        feature_names.append(f"{feat}_t-{LOOKBACK-i}")
    feature_names.extend([f"{feat}_mean", f"{feat}_std", f"{feat}_max", f"{feat}_min"])

importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': cpu_model.feature_importances_
}).sort_values('Importance', ascending=False)

print(importance_df.head(10).to_string(index=False))

# ========================================
# 🧪 SAMPLE PREDICTION
# ========================================

print("\n🔮 Sample Prediction (1 hour ahead):")
print(f"{'Metric':<15} {'Predicted':<12} {'Actual':<12} {'Error':<12} {'Error %':<12}")
print("=" * 70)

sample_idx = -1
for i, metric in enumerate(features):
    pred_val = predictions[metric][sample_idx]
    actual_val = actuals[metric][sample_idx]
    error = abs(pred_val - actual_val)
    error_pct = (error / actual_val * 100) if actual_val != 0 else 0
    
    print(f"{metric:<15} {pred_val:<12.2f} {actual_val:<12.2f} {error:<12.2f} {error_pct:<12.2f}%")

# ========================================
# 📊 MODEL STATISTICS
# ========================================

print("\n📊 Overall Model Performance:")
print(f"{'Metric':<15} {'MAE':<12} {'RMSE':<12} {'MAPE %':<12}")
print("=" * 55)

for metric in features:
    mae = np.mean(np.abs(predictions[metric] - actuals[metric]))
    rmse = np.sqrt(np.mean((predictions[metric] - actuals[metric])**2))
    mape = np.mean(np.abs((actuals[metric] - predictions[metric]) / actuals[metric])) * 100
    
    print(f"{metric:<15} {mae:<12.2f} {rmse:<12.2f} {mape:<12.2f}")

print("\n🎉 Model training complete!")
print(f"📁 Models saved to: xgboost_forecasters.pkl")
print(f"📁 Metadata saved to: model_metadata.pkl")
print(f"📁 Results chart: forecast_results.png")
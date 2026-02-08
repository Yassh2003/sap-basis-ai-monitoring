import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
from datetime import datetime, timedelta
import json
import os

# ========================================
# 🔧 CONFIGURATION
# ========================================

LOOKBACK = 12
FORECAST = 12
FEATURES = ["CPU", "Memory", "Disk", "Response_Time", "Busy_WP", "Failed_Jobs"]

# ========================================
# 📊 LOAD TRAINING METADATA
# ========================================

@st.cache_data(ttl=30)  # Cache for 30 seconds (auto-refresh)
def load_training_metadata():
    """Load model training metadata"""
    metadata_file = "../model/training_metadata.json"
    
    if os.path.exists(metadata_file):
        try:
            with open(metadata_file, 'r') as f:
                return json.load(f)
        except:
            return None
    return None

# ========================================
# 📦 LOAD MODEL & DATA
# ========================================

@st.cache_resource(ttl=60)  # Reload model every 60 seconds
def load_resources():
    """Load models and data (with auto-refresh for retraining)"""
    try:
        models = joblib.load("../model/xgboost_forecasters.pkl")
        df = pd.read_excel("../data/sap_basis_metrics_500.xlsx")
        return models, df, None
    except Exception as e:
        return None, None, str(e)

models, df, error = load_resources()

# ========================================
# 🔮 PREPARE INPUT FOR PREDICTION
# ========================================

def prepare_input_features(df, lookback=12):
    """Prepare features from last lookback intervals"""
    features_list = []
    
    latest_data = df[FEATURES].tail(lookback)
    
    for feature in FEATURES:
        # Last 12 values
        features_list.extend(latest_data[feature].values)
        
        # Statistical features
        features_list.append(latest_data[feature].mean())
        features_list.append(latest_data[feature].std())
        features_list.append(latest_data[feature].max())
        features_list.append(latest_data[feature].min())
    
    return np.array(features_list).reshape(1, -1)

# ========================================
# 🎨 PAGE CONFIGURATION
# ========================================

st.set_page_config(
    page_title="SAP BASIS AI Forecasting", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# ========================================
# 🧠 SIDEBAR - MODEL STATUS
# ========================================

st.sidebar.header("🧠 Model Status")

training_meta = load_training_metadata()

if training_meta and training_meta.get("last_training_time"):
    st.sidebar.success("✅ Model Active")
    
    # Training info
    st.sidebar.metric(
        "Total Trainings", 
        training_meta["total_trainings"]
    )
    
    st.sidebar.metric(
        "Dataset Size", 
        f"{training_meta['last_training_rows']:,} rows"
    )
    
    # Last training time
    st.sidebar.info(f"🕒 **Last Trained:**\n{training_meta['last_training_time']}")
    
    # Model accuracy
    if training_meta.get("model_accuracy"):
        st.sidebar.subheader("📊 Model Accuracy")
        
        # Show key metrics
        for metric in ["CPU", "Memory"]:
            if metric in training_meta["model_accuracy"]:
                acc = training_meta["model_accuracy"][metric]
                mape = acc.get("MAPE", 0)
                
                # Color code accuracy
                if mape < 5:
                    st.sidebar.success(f"✅ {metric}: {mape:.1f}% error")
                elif mape < 10:
                    st.sidebar.warning(f"⚠️ {metric}: {mape:.1f}% error")
                else:
                    st.sidebar.error(f"❌ {metric}: {mape:.1f}% error")
        
        # Expandable full accuracy
        with st.sidebar.expander("📈 Full Accuracy Report"):
            for metric, acc in training_meta["model_accuracy"].items():
                st.write(f"**{metric}:**")
                st.write(f"  - MAE: {acc['MAE']:.2f}")
                st.write(f"  - RMSE: {acc['RMSE']:.2f}")
                st.write(f"  - MAPE: {acc['MAPE']:.1f}%")
else:
    st.sidebar.warning("⚠️ Model not trained yet")
    st.sidebar.info("Run auto_merge.py to train the model")

# ========================================
# ⚙️ SIDEBAR - SETTINGS
# ========================================

st.sidebar.header("⚙️ Settings")

auto_refresh = st.sidebar.checkbox("Auto-refresh (30s)", value=False)

if auto_refresh:
    st.sidebar.success("🔄 Auto-refresh enabled")
    # This will cause Streamlit to rerun
    import time
    time.sleep(30)
    st.rerun()
else:
    if st.sidebar.button("🔄 Refresh Now"):
        st.rerun()

# Dataset info
if df is not None:
    st.sidebar.metric("Current Records", f"{len(df):,}")
    
    if len(df) > 0:
        latest_time = df['Time'].iloc[-1] if 'Time' in df.columns else "N/A"
        st.sidebar.info(f"📅 **Latest Data:**\n{latest_time}")

# ========================================
# 🎨 MAIN DASHBOARD
# ========================================

st.title("🚀 SAP BASIS AI Predictive Monitoring")
st.caption("Live Time-Series Forecasting with XGBoost")

# ========================================
# ❌ ERROR HANDLING
# ========================================

if error or models is None or df is None:
    st.error("❌ **System Error**")
    st.error(f"Unable to load models or data: {error}")
    st.info("💡 **Troubleshooting:**")
    st.write("1. Ensure model is trained: `cd model && python train_timeseries_model.py`")
    st.write("2. Check if data file exists: `data/sap_basis_metrics_500.xlsx`")
    st.write("3. Restart the dashboard")
    st.stop()

if len(df) < LOOKBACK + FORECAST:
    st.error(f"❌ Insufficient data. Need at least {LOOKBACK + FORECAST} records.")
    st.info(f"Current records: {len(df)}")
    st.stop()

# ========================================
# 📊 MAKE PREDICTIONS
# ========================================

try:
    input_features = prepare_input_features(df, lookback=LOOKBACK)
    
    predictions = {}
    for metric in FEATURES:
        pred = models[metric].predict(input_features)[0]
        predictions[metric] = pred
    
    # Current values
    current_values = df[FEATURES].iloc[-1]
    
except Exception as e:
    st.error(f"❌ Prediction error: {str(e)}")
    st.info("Try retraining the model with latest data")
    st.stop()

# ========================================
# 🎯 STATUS DETERMINATION
# ========================================

def get_status(cpu, memory, failed_jobs):
    if cpu > 85 or memory > 85 or failed_jobs > 2:
        return "🔴 CRITICAL", "error"
    elif cpu > 70 or memory > 70 or failed_jobs > 0:
        return "🟡 WARNING", "warning"
    else:
        return "🟢 NORMAL", "success"

current_status, current_color = get_status(
    current_values["CPU"], 
    current_values["Memory"], 
    current_values["Failed_Jobs"]
)

predicted_status, predicted_color = get_status(
    predictions["CPU"],
    predictions["Memory"],
    predictions["Failed_Jobs"]
)

# ========================================
# 📈 HEADER METRICS
# ========================================

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Current Status", 
        current_status,
        help="Current system health status"
    )

with col2:
    status_change = current_status != predicted_status
    st.metric(
        "Predicted (1 Hour)",
        predicted_status,
        delta="⚠️ Status Change" if status_change else "✓ Stable",
        delta_color="inverse" if status_change else "normal",
        help="AI-predicted status in 1 hour"
    )

with col3:
    current_time = datetime.now()
    forecast_time = current_time + timedelta(hours=1)
    st.metric(
        "Forecast Time", 
        forecast_time.strftime("%H:%M"),
        delta="+1 hour",
        help="Prediction timestamp"
    )

with col4:
    # Confidence indicator
    if training_meta and training_meta.get("model_accuracy"):
        cpu_mape = training_meta["model_accuracy"].get("CPU", {}).get("MAPE", 0)
        mem_mape = training_meta["model_accuracy"].get("Memory", {}).get("MAPE", 0)
        avg_mape = (cpu_mape + mem_mape) / 2
        
        confidence = max(0, 100 - avg_mape)
        
        st.metric(
            "Model Confidence",
            f"{confidence:.1f}%",
            help=f"Based on prediction accuracy (MAPE: {avg_mape:.1f}%)"
        )

# ========================================
# 🔔 ALERT BANNER
# ========================================

st.markdown("---")

if predicted_color == "error":
    st.error("⚠️ **CRITICAL CONDITION PREDICTED IN 1 HOUR!** Take preventive action now.")
    
    # Action items
    with st.expander("🚨 Recommended Actions"):
        st.write("**Immediate Actions:**")
        if predictions["CPU"] > 85:
            st.write("- 🔴 Stop non-critical background jobs")
            st.write("- 🔴 Review long-running processes in SM50")
        if predictions["Memory"] > 85:
            st.write("- 🔴 Check for memory leaks in ST22")
            st.write("- 🔴 Review buffer configurations in ST02")
        if predictions["Failed_Jobs"] > 2:
            st.write("- 🔴 Investigate failing jobs in SM37")
            st.write("- 🔴 Check system logs in SM21")

elif predicted_color == "warning":
    st.warning("⚡ **WARNING CONDITION PREDICTED IN 1 HOUR.** Monitor closely.")
    
    with st.expander("⚠️ Recommended Monitoring"):
        st.write("- 🟡 Monitor CPU trends in ST06")
        st.write("- 🟡 Review memory usage patterns")
        st.write("- 🟡 Check scheduled batch job timing")

else:
    st.success("✅ System expected to remain stable. No action required.")

st.markdown("---")

# ========================================
# 📊 COMPARISON TABLE
# ========================================

st.header("📊 Current vs Predicted Metrics")

comparison_data = []
for metric in FEATURES:
    current = current_values[metric]
    predicted = predictions[metric]
    change = predicted - current
    change_pct = (change / current * 100) if current != 0 else 0
    
    # Determine risk level
    if metric in ["CPU", "Memory"]:
        if predicted > 85:
            risk = "🔴 High"
        elif predicted > 70:
            risk = "🟡 Medium"
        else:
            risk = "🟢 Low"
    elif metric == "Failed_Jobs":
        if predicted > 2:
            risk = "🔴 High"
        elif predicted > 0:
            risk = "🟡 Medium"
        else:
            risk = "🟢 Low"
    else:
        risk = "—"
    
    comparison_data.append({
        "Metric": metric,
        "Current": f"{current:.2f}",
        "Predicted (1H)": f"{predicted:.2f}",
        "Change": f"{change:+.2f}",
        "Change %": f"{change_pct:+.2f}%",
        "Risk": risk
    })

comparison_df = pd.DataFrame(comparison_data)

# Color-code the table
st.dataframe(
    comparison_df,
    use_container_width=True,
    hide_index=True
)

# ========================================
# 📈 INTERACTIVE CHARTS
# ========================================

st.header("📈 Forecast Visualization")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(FEATURES)
tabs = [tab1, tab2, tab3, tab4, tab5, tab6]

for i, (tab, metric) in enumerate(zip(tabs, FEATURES)):
    with tab:
        col_chart, col_stats = st.columns([3, 1])
        
        with col_chart:
            # Historical data (last 50 points)
            historical = df[metric].tail(50).values
            historical_time = list(range(-len(historical), 0))
            
            # Predicted value
            predicted_value = predictions[metric]
            
            # Create figure
            fig = go.Figure()
            
            # Historical line
            fig.add_trace(go.Scatter(
                x=historical_time,
                y=historical,
                mode='lines',
                name='Historical',
                line=dict(color='#1f77b4', width=2),
                hovertemplate='Time: %{x}<br>Value: %{y:.2f}<extra></extra>'
            ))
            
            # Current point
            fig.add_trace(go.Scatter(
                x=[0],
                y=[current_values[metric]],
                mode='markers',
                name='Current',
                marker=dict(color='#2ca02c', size=14, line=dict(color='white', width=2)),
                hovertemplate='Current: %{y:.2f}<extra></extra>'
            ))
            
            # Predicted point
            fig.add_trace(go.Scatter(
                x=[12],
                y=[predicted_value],
                mode='markers',
                name='Predicted (1H)',
                marker=dict(color='#d62728', size=16, symbol='star', 
                           line=dict(color='white', width=2)),
                hovertemplate='Predicted: %{y:.2f}<extra></extra>'
            ))
            
            # Forecast line
            fig.add_trace(go.Scatter(
                x=[0, 12],
                y=[current_values[metric], predicted_value],
                mode='lines',
                name='Forecast Trend',
                line=dict(color='#d62728', width=3, dash='dash'),
                hovertemplate='%{y:.2f}<extra></extra>'
            ))
            
            # Thresholds
            if metric in ["CPU", "Memory"]:
                fig.add_hline(
                    y=85, 
                    line_dash="dot", 
                    line_color="rgba(255, 0, 0, 0.5)", 
                    annotation_text="Critical (85%)",
                    annotation_position="right"
                )
                fig.add_hline(
                    y=70, 
                    line_dash="dot", 
                    line_color="rgba(255, 165, 0, 0.5)", 
                    annotation_text="Warning (70%)",
                    annotation_position="right"
                )
            
            fig.update_layout(
                title=f"{metric} - 1 Hour Forecast",
                xaxis_title="Time Intervals (5 min each)",
                yaxis_title=metric,
                hovermode='x unified',
                height=400,
                showlegend=True,
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="right",
                    x=1
                )
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        with col_stats:
            st.subheader("Statistics")
            
            # Current stats
            st.metric("Current", f"{current_values[metric]:.2f}")
            st.metric("Predicted", f"{predicted_value:.2f}")
            
            change = predicted_value - current_values[metric]
            change_pct = (change / current_values[metric] * 100) if current_values[metric] != 0 else 0
            
            st.metric("Change", f"{change:+.2f}", delta=f"{change_pct:+.1f}%")
            
            # Historical stats
            st.divider()
            st.caption("Last 50 intervals:")
            st.write(f"**Min:** {historical.min():.2f}")
            st.write(f"**Max:** {historical.max():.2f}")
            st.write(f"**Avg:** {historical.mean():.2f}")
            st.write(f"**Std:** {historical.std():.2f}")

# ========================================
# 🧠 AI INSIGHTS
# ========================================

st.header("🧠 AI Insights & Recommendations")

col1, col2 = st.columns(2)

with col1:
    st.subheader("🔥 Top Risk Factors")
    
    risks = []
    for metric in FEATURES:
        change = abs(predictions[metric] - current_values[metric])
        change_pct = abs((change / current_values[metric]) * 100) if current_values[metric] != 0 else 0
        
        # Risk score calculation
        if metric in ["CPU", "Memory"]:
            risk_score = (predictions[metric] / 100) * (1 + change_pct / 100)
        elif metric == "Failed_Jobs":
            risk_score = predictions[metric] * 10
        else:
            risk_score = change_pct
        
        risks.append((metric, change, change_pct, risk_score))
    
    risks.sort(key=lambda x: x[3], reverse=True)
    
    for i, (metric, change, change_pct, risk_score) in enumerate(risks[:3], 1):
        st.write(f"**{i}. {metric}**")
        st.write(f"   Change: {change:+.2f} ({change_pct:+.1f}%)")
        st.write(f"   Risk Score: {risk_score:.2f}")
        st.divider()

with col2:
    st.subheader("💡 Action Items")
    
    actions_needed = False
    
    if predictions["CPU"] > 85:
        st.error("**🔴 CPU Critical:**")
        st.write("- Stop non-critical background jobs")
        st.write("- Review long-running processes (SM50)")
        actions_needed = True
    elif predictions["CPU"] > 70:
        st.warning("**🟡 CPU Warning:**")
        st.write("- Monitor CPU-intensive processes")
        st.write("- Check workload distribution")
        actions_needed = True
    
    if predictions["Memory"] > 85:
        st.error("**🔴 Memory Critical:**")
        st.write("- Check for memory leaks (ST22)")
        st.write("- Review buffer configurations (ST02)")
        actions_needed = True
    elif predictions["Memory"] > 70:
        st.warning("**🟡 Memory Warning:**")
        st.write("- Monitor memory consumption trends")
        st.write("- Review buffer hit ratios")
        actions_needed = True
    
    if predictions["Failed_Jobs"] > 2:
        st.error("**🔴 Failed Jobs Critical:**")
        st.write("- Investigate root cause (SM37)")
        st.write("- Check system logs (SM21)")
        actions_needed = True
    elif predictions["Failed_Jobs"] > 0:
        st.warning("**🟡 Failed Jobs Warning:**")
        st.write("- Monitor job execution patterns")
        actions_needed = True
    
    if not actions_needed:
        st.success("**✅ No immediate action required**")
        st.write("System is operating within normal parameters")

# ========================================
# 📊 FOOTER INFO
# ========================================

st.markdown("---")
st.caption(f"🕒 Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | "
          f"📊 Dataset: {len(df):,} records | "
          f"🧠 Model: XGBoost Time-Series Forecasting")

# Debug info (optional - can be removed for production)
with st.expander("🔧 Debug Information"):
    st.write("**System Configuration:**")
    st.json({
        "Lookback": LOOKBACK,
        "Forecast Horizon": FORECAST,
        "Features": FEATURES,
        "Dataset Size": len(df),
        "Model Type": "XGBoost Regressor",
        "Prediction Time": datetime.now().isoformat()
    })
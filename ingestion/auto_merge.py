import pandas as pd
import os
from datetime import datetime
import time
import subprocess

# ========================================
# CONFIG
# ========================================

MASTER_FILE = "../data/sap_basis_metrics_500.xlsx"
INCOMING_FOLDER = "../data/incoming/"
RETRAIN_SCRIPT = "../model/auto_retrain.py"

last_row_count = 0

print("SAP BASIS Auto-Merge Tool (with Auto-Retrain)")
print("=" * 60)
print("Drop Excel files into: data/incoming/")
print("Auto-merge every 10 seconds")
print("Auto-retrain when data grows by 10%")
print("Press Ctrl+C to stop")
print("=" * 60 + "\n")

os.makedirs(INCOMING_FOLDER, exist_ok=True)

# ========================================
# FUNCTIONS
# ========================================

def trigger_retrain():
    """Trigger model retraining"""
    print("\n[RETRAIN] Triggering model retraining...")
    print("="*60)
    
    try:
        result = subprocess.run(
            ["python", RETRAIN_SCRIPT],
            cwd=os.path.dirname(RETRAIN_SCRIPT),
            capture_output=True,
            text=True,
            encoding='utf-8'
        )
        
        print(result.stdout)
        
        if result.returncode == 0:
            print("[SUCCESS] Retraining completed successfully\n")
        else:
            print(f"[WARN] Retraining had issues:\n{result.stderr}\n")
            
    except Exception as e:
        print(f"[ERROR] Retrain error: {str(e)}\n")

def merge_new_files():
    """Check for new files and merge them"""
    global last_row_count
    
    files = [f for f in os.listdir(INCOMING_FOLDER) 
             if f.endswith('.xlsx') and not f.startswith('~')]
    
    if not files:
        return
    
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Found {len(files)} new file(s)")
    
    # Load master data
    try:
        df_master = pd.read_excel(MASTER_FILE)
        initial_count = len(df_master)
        print(f"   [DATA] Master file: {initial_count} records")
    except:
        print("   [WARN] Master file not found, creating new")
        df_master = pd.DataFrame()
        initial_count = 0
    
    # Process files
    total_added = 0
    
    for filename in files:
        filepath = os.path.join(INCOMING_FOLDER, filename)
        
        try:
            df_new = pd.read_excel(filepath)
            print(f"   [FILE] {filename}: {len(df_new)} records")
            
            df_master = pd.concat([df_master, df_new], ignore_index=True)
            total_added += len(df_new)
            
            os.remove(filepath)
            print(f"   [OK] Merged & deleted {filename}")
            
        except Exception as e:
            print(f"   [ERROR] Error with {filename}: {str(e)}")
    
    # Save if changes made
    if total_added > 0:
        df_master.to_excel(MASTER_FILE, index=False)
        new_count = len(df_master)
        print(f"   [SAVE] Saved! Total records: {new_count}")
        print(f"   [ADD] Added: {total_added} new records")
        
        # Check if retraining needed
        if last_row_count > 0:
            growth = new_count - last_row_count
            growth_pct = (growth / last_row_count) * 100
            
            print(f"   [GROWTH] +{growth} rows ({growth_pct:.1f}%)")
            
            # Trigger retrain if significant growth
            if growth >= 50 or growth_pct >= 10:
                print(f"   [INFO] Significant data growth detected!")
                trigger_retrain()
        
        last_row_count = new_count
        print()

# ========================================
# RUN CONTINUOUSLY
# ========================================

# Get initial row count
try:
    df = pd.read_excel(MASTER_FILE)
    last_row_count = len(df)
    print(f"[INIT] Starting with {last_row_count} records\n")
except:
    last_row_count = 0
    print("[INIT] Starting with empty dataset\n")

try:
    while True:
        merge_new_files()
        time.sleep(10)
        
except KeyboardInterrupt:
    print("\n\n[STOP] Auto-merge stopped by user")
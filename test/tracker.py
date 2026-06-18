import os
import time
import psutil
import pandas as pd
from datetime import datetime

# Attempt to import GPUtil
try:
    import GPUtil
except ImportError:
    GPUtil = None

EXCEL_FILE = 'hardware_usage.xlsx'

def get_hardware_stats():
    """Fetches the current CPU, RAM, and GPU stats."""
    cpu_usage = psutil.cpu_percent(interval=None)
    ram_usage = psutil.virtual_memory().percent
    
    gpu_stats = []
    if GPUtil:
        gpus = GPUtil.getGPUs()
        for gpu in gpus:
            gpu_stats.append({
                'id': gpu.id,
                'name': gpu.name,
                'load': gpu.load * 100,
                'memory_util': gpu.memoryUtil * 100,
                'memory_total': gpu.memoryTotal,
                'memory_used': gpu.memoryUsed,
                'temperature': gpu.temperature
            })
            
    # For simplicity if no GPU is found or library is missing, provide empty/zeros
    if not gpu_stats:
        gpu_stats = [{
            'id': 0,
            'name': 'No GPU / Not Found',
            'load': 0.0,
            'memory_util': 0.0,
            'memory_total': 0,
            'memory_used': 0,
            'temperature': 0
        }]
    
    # We will log the first GPU's stats to keep the dataframe simple,
    # or you can expand this to multiple rows/columns if needed.
    gpu = gpu_stats[0]
    
    return {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'cpu_percent': cpu_usage,
        'ram_percent': ram_usage,
        'gpu_name': gpu['name'],
        'gpu_load_percent': gpu['load'],
        'gpu_mem_percent': gpu['memory_util'],
        'gpu_mem_used_mb': gpu['memory_used'],
        'gpu_temp_c': gpu['temperature']
    }

def init_excel():
    if not os.path.exists(EXCEL_FILE):
        df = pd.DataFrame(columns=[
            'timestamp', 'cpu_percent', 'ram_percent', 
            'gpu_name', 'gpu_load_percent', 'gpu_mem_percent', 
            'gpu_mem_used_mb', 'gpu_temp_c', 'active_api'
        ])
        df.to_excel(EXCEL_FILE, index=False)

def log_stats(active_api="None"):
    """Appends current stats to the excel sheet."""
    init_excel()
    stats = get_hardware_stats()
    stats['active_api'] = active_api
    
    # Read existing
    try:
        df = pd.read_excel(EXCEL_FILE)
    except Exception:
        df = pd.DataFrame()
        
    new_row = pd.DataFrame([stats])
    df = pd.concat([df, new_row], ignore_index=True)
    
    # Save back
    df.to_excel(EXCEL_FILE, index=False)

if __name__ == "__main__":
    # Test logging
    init_excel()
    log_stats("Test")
    print("Logged test stats.")

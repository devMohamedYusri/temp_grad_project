import streamlit as st
import pandas as pd
import time
import os
import sys
import threading
import requests
from streamlit.runtime.scriptrunner import add_script_run_ctx

# Add parent directory to path so we can import src if needed
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tracker import log_stats, EXCEL_FILE, init_excel

try:
    import torch
except ImportError:
    torch = None

st.set_page_config(page_title="Hardware & GPU Tracker", layout="wide")

# Ensure the excel file exists
init_excel()

# ---------------------------------------------------------------------------
# Sidebar Settings
# ---------------------------------------------------------------------------
st.sidebar.title("Configuration")

# Connection Settings
api_base = st.sidebar.text_input("API Base URL", value="http://localhost:8000")

# Try to load default API key from settings / env
default_api_key = ""
try:
    from src.core.config import settings
    if settings.api_key:
        default_api_key = settings.api_key
except Exception:
    pass

api_key = st.sidebar.text_input("X-API-Key", value=default_api_key, type="password")
mode = st.sidebar.selectbox("Execution Mode", ["Live API (online)", "Simulation (offline)"])

# Tracking Control
st.sidebar.markdown("---")
st.sidebar.subheader("Hardware Tracking")

# Background tracking thread
def tracking_loop():
    while st.session_state.get('is_running', False):
        active_api = st.session_state.get('active_api', 'Idle')
        log_stats(active_api)
        time.sleep(1) # Log every second

if 'is_running' not in st.session_state:
    st.session_state.is_running = False

if 'active_api' not in st.session_state:
    st.session_state.active_api = 'Idle'

if st.sidebar.button("Start Tracking" if not st.session_state.is_running else "Stop Tracking"):
    st.session_state.is_running = not st.session_state.is_running
    if st.session_state.is_running:
        thread = threading.Thread(target=tracking_loop, daemon=True)
        add_script_run_ctx(thread)
        thread.start()
        st.sidebar.success("Tracking active!")
    else:
        st.sidebar.warning("Tracking stopped.")

st.sidebar.info(f"Current API: {st.session_state.active_api}")

# Initialize session state for detected items (sourcing flow helper)
if 'detected_items' not in st.session_state:
    st.session_state.detected_items = []

# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------
def get_headers():
    return {"X-API-Key": api_key}

def dummy_gpu_task(duration_sec=5):
    """Generates local GPU load for offline simulation testing."""
    end_time = time.time() + duration_sec
    size = 4000
    
    if torch and torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
        
    while time.time() < end_time:
        if torch:
            a = torch.randn(size, size, device=device)
            b = torch.randn(size, size, device=device)
            c = torch.matmul(a, b)
            time.sleep(0.1)
        else:
            for _ in range(1000000):
                pass
            time.sleep(0.1)

def poll_task(task_id, api_name):
    """Polls a queued background task until completion."""
    url = f"{api_base}/tasks/{task_id}"
    st.info(f"Task queued. ID: {task_id}. Polling status...")
    
    status_placeholder = st.empty()
    
    while True:
        try:
            r = requests.get(url, headers=get_headers())
            if r.status_code == 200:
                task_data = r.json()
                status = task_data.get("status", "unknown")
                status_placeholder.write(f"Task Status: **{status}**")
                
                if status in ["completed", "failed"]:
                    return task_data
            else:
                st.error(f"Error polling task: {r.status_code} - {r.text}")
                return None
        except Exception as e:
            st.error(f"Failed to connect to API: {e}")
            return None
        time.sleep(2)

def run_endpoint_request(api_name, method, endpoint, json_data=None, form_data=None, is_queued=False):
    """Sends the API request, handles the logging state, and optional polling."""
    st.session_state.active_api = api_name
    
    if mode == "Simulation (offline)":
        st.info(f"[Simulation] Running {api_name} for 5 seconds...")
        dummy_gpu_task(duration_sec=5)
        st.success(f"[Simulation] Completed {api_name}!")
        st.session_state.active_api = 'Idle'
        return {"status": "completed", "simulated": True}
        
    url = f"{api_base}{endpoint}"
    st.info(f"Sending request to {endpoint}...")
    
    try:
        if method == "POST":
            if form_data:
                r = requests.post(url, data=form_data, headers=get_headers())
            else:
                r = requests.post(url, json=json_data, headers=get_headers())
        else:
            r = requests.get(url, params=json_data, headers=get_headers())
            
        if r.status_code in [200, 201]:
            res = r.json()
            if is_queued and "task_id" in res:
                task_result = poll_task(res["task_id"], api_name)
                st.session_state.active_api = 'Idle'
                return task_result
            else:
                st.success("Request succeeded!")
                st.session_state.active_api = 'Idle'
                return res
        else:
            st.error(f"API Error ({r.status_code}): {r.text}")
    except Exception as e:
        st.error(f"Connection failed: {e}")
        
    st.session_state.active_api = 'Idle'
    return None

# Sample Images Helper
SAMPLES = {
    "Living Room": "https://images.unsplash.com/photo-1616486338812-3dadae4b4ace?w=800",
    "Bedroom": "https://images.unsplash.com/photo-1616594039964-ae9021a400a0?w=800",
    "Kitchen": "https://images.unsplash.com/photo-1556911220-e15b29be8c8f?w=800"
}

def sample_selector(key_prefix):
    choice = st.selectbox("Or choose a preset sample image:", ["Custom URL"] + list(SAMPLES.keys()), key=f"{key_prefix}_sample")
    if choice != "Custom URL":
        return SAMPLES[choice]
    return ""

# ---------------------------------------------------------------------------
# Tabs Setup
# ---------------------------------------------------------------------------
st.title("Interior Design & Sourcing GPU Benchmark Tracker")
st.markdown("Track hardware load when running real design model endpoints on the GPU.")

tab_validate, tab_redesign, tab_scratch, tab_full_home, tab_enhance, tab_detect, tab_source_item, tab_source_batch, tab_history, tab_excel = st.tabs([
    "1. Validate Room",
    "2. Redesign Room",
    "3. Generate (Scratch)",
    "4. Full Home",
    "5. Enhance",
    "6. Detect Items",
    "7. Source Item",
    "8. Source Image Batch",
    "9. Task & History",
    "📊 Realtime Excel Data"
])

# 1. Validate Image
with tab_validate:
    st.header("Validate Room Image")
    st.markdown("Checks if an uploaded image is a valid interior room suitable for design.")
    
    preset_url = sample_selector("validate")
    image_url = st.text_input("Room Image URL", value=preset_url or SAMPLES["Living Room"], key="validate_url")
    
    if st.button("Run Validation", key="btn_validate"):
        res = run_endpoint_request("Validate", "POST", "/validate", form_data={"image_url": image_url})
        if res:
            st.json(res)

# 2. Redesign Room
with tab_redesign:
    st.header("Redesign Room")
    st.markdown("Transforms a room layout using a given style (driven by ControlNet/LoRA).")
    
    preset_url = sample_selector("redesign")
    image_url = st.text_input("Room Image URL", value=preset_url or SAMPLES["Living Room"], key="redesign_url")
    style = st.selectbox("Design Style", ["Modern", "Classic", "Minimalist", "Industrial", "Bohemian", "Japandi", "Scandi"], key="redesign_style")
    
    if st.button("Run Redesign", key="btn_redesign"):
        res = run_endpoint_request(
            "Redesign", "POST", "/generate/redesign", 
            json_data={"image_url": image_url, "style": style},
            is_queued=True
        )
        if res:
            st.json(res)
            output_img = res.get("output_image_path")
            if output_img:
                st.markdown(f"**Output Image Path**: `{output_img}`")
                # Attempt to retrieve local image if served, or just list path
                st.info("The generated image is saved at the output path.")

# 3. Generate from Scratch
with tab_scratch:
    st.header("Generate Room from Scratch")
    st.markdown("Generates a completely new room interior design from a text prompt.")
    
    prompt = st.text_area("Prompt", "A highly detailed, modern minimalist living room with a large sofa and concrete walls")
    style = st.selectbox("Design Style", ["Modern", "Classic", "Minimalist", "Industrial", "Bohemian", "Japandi"], key="scratch_style")
    room_type = st.text_input("Room Type", "living room")
    aspect_ratio = st.selectbox("Aspect Ratio", ["landscape", "portrait", "square"], key="scratch_aspect")
    
    preset_style_url = sample_selector("scratch_style_img")
    style_image_url = st.text_input("Style Reference Image URL (Optional)", value=preset_style_url, key="scratch_style_img_url")
    negative_prompt = st.text_input("Negative Prompt (Optional)", "", key="scratch_neg")
    
    if st.button("Generate Room", key="btn_scratch"):
        req_data = {
            "prompt": prompt,
            "style": style,
            "room_type": room_type,
            "aspect_ratio": aspect_ratio,
            "style_image_url": style_image_url if style_image_url else None,
            "negative_prompt": negative_prompt if negative_prompt else None
        }
        res = run_endpoint_request("Scratch", "POST", "/generate/scratch", json_data=req_data, is_queued=True)
        if res:
            st.json(res)
            output_img = res.get("output_image_path")
            if output_img:
                st.markdown(f"**Output Image Path**: `{output_img}`")

# 4. Full Home
with tab_full_home:
    st.header("Full Home Generation")
    st.markdown("Generates multiple rooms sequentially under a single consistent design theme.")
    
    room_types_input = st.text_input("Room Types (comma separated)", "living room, bedroom, kitchen")
    style = st.selectbox("Design Style", ["Modern", "Classic", "Minimalist", "Industrial", "Bohemian", "Japandi"], key="fullhome_style")
    aspect_ratio = st.selectbox("Aspect Ratio", ["landscape", "portrait", "square"], key="fullhome_aspect")
    
    preset_style_url = sample_selector("fullhome_style_img")
    style_image_url = st.text_input("Style Reference Image URL (Optional)", value=preset_style_url, key="fullhome_style_img_url")
    negative_prompt = st.text_input("Negative Prompt (Optional)", "", key="fullhome_neg")
    
    if st.button("Generate Full Home", key="btn_fullhome"):
        rooms = [r.strip() for r in room_types_input.split(",") if r.strip()]
        req_data = {
            "room_types": rooms,
            "style": style,
            "aspect_ratio": aspect_ratio,
            "style_image_url": style_image_url if style_image_url else None,
            "negative_prompt": negative_prompt if negative_prompt else None
        }
        res = run_endpoint_request("Full Home", "POST", "/generate/full-home", json_data=req_data, is_queued=True)
        if res:
            st.json(res)
            metadata = res.get("metadata", {})
            room_images = metadata.get("room_images", {})
            if room_images:
                st.subheader("Generated Room Images:")
                for r_name, r_path in room_images.items():
                    st.write(f"- **{r_name}**: `{r_path}`")

# 5. Enhance Image
with tab_enhance:
    st.header("Enhance / Upscale Image")
    st.markdown("Manually triggers high-res upscaling for a completed task's output.")
    
    task_id = st.text_input("Completed Task ID")
    enhance_prompt = st.text_input("Refined Prompt for Upscaler", "raw photo, photorealistic, 8k, sharp focus")
    
    if st.button("Run Enhancement", key="btn_enhance"):
        res = run_endpoint_request("Enhance", "POST", "/generate/enhance", form_data={"task_id": task_id, "prompt": enhance_prompt})
        if res:
            st.json(res)

# 6. Detect Items
with tab_detect:
    st.header("Detect Items")
    st.markdown("Identifies all furniture and decor items in an interior design image.")
    
    preset_url = sample_selector("detect")
    image_url = st.text_input("Image URL to Analyze", value=preset_url or SAMPLES["Living Room"], key="detect_url")
    
    if st.button("Run Detection", key="btn_detect"):
        res = run_endpoint_request("Detect Items", "POST", "/analyze/detect", json_data={"image_url": image_url})
        if res:
            st.session_state.detected_items = res.get("items", [])
            st.success(f"Detected {len(st.session_state.detected_items)} items. These have been cached for the 'Source Item' tab.")
            st.json(res)

# 7. Source Item
with tab_source_item:
    st.header("Source Furniture Item")
    st.markdown("Find purchase links and metadata for a specific detected item.")
    
    if not st.session_state.detected_items:
        st.warning("⚠️ No items detected yet. Go to the '6. Detect Items' tab and run a detection first to populate this dropdown.")
    else:
        # Create dropdown options from cached detected items
        item_options = {f"{i['label']} (Conf: {i['confidence']:.2f}) - {i['id']}": i for i in st.session_state.detected_items}
        selected_option = st.selectbox("Select Detected Item:", list(item_options.keys()))
        selected_item = item_options[selected_option]
        
        # Display auto-filled parameters
        st.info(f"Selected Item ID: {selected_item['id']}")
        label_val = st.text_input("Item Label", value=selected_item['label'])
        bbox_val = st.text_input("Bounding Box JSON", value=str(selected_item['box']))
        crop_path_val = st.text_input("Crop Path", value=selected_item.get('crop_path') or selected_item.get('crop_url', ''))
        
        if st.button("Run Sourcing for Item", key="btn_source_item"):
            try:
                import json
                bbox_list = json.loads(bbox_val)
            except Exception:
                bbox_list = selected_item['box']
                
            req_data = {
                "item_id": selected_item['id'],
                "label": label_val,
                "bbox_json": bbox_list,
                "crop_path": crop_path_val
            }
            res = run_endpoint_request("Source Item", "POST", "/source/item", json_data=req_data)
            if res:
                st.json(res)

# 8. Source Image Batch
with tab_source_batch:
    st.header("Batch Image Sourcing")
    st.markdown("Combines detection and sourcing: finds purchase links for all furniture in an image in parallel.")
    
    preset_url = sample_selector("source_batch")
    image_url = st.text_input("Image URL to Batch Source", value=preset_url or SAMPLES["Living Room"], key="source_batch_url")
    
    if st.button("Run Batch Sourcing", key="btn_source_batch"):
        res = run_endpoint_request("Batch Source", "POST", "/source/image", json_data={"image_url": image_url}, is_queued=True)
        if res:
            st.json(res)

# 9. Task & History
with tab_history:
    st.header("Task Status & History")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Query Task Status")
        query_task_id = st.text_input("Enter Task ID to Check")
        if st.button("Get Task Status"):
            if query_task_id:
                res = run_endpoint_request("Get Task", "GET", f"/tasks/{query_task_id}")
                if res:
                    st.json(res)
            else:
                st.warning("Please enter a Task ID.")
                
    with col2:
        st.subheader("Recent Task History")
        history_limit = st.slider("Max Records", 5, 50, 20)
        if st.button("Retrieve History"):
            res = run_endpoint_request("Get History", "GET", "/history", json_data={"limit": history_limit})
            if res:
                st.json(res)

# 10. Realtime Excel Data
with tab_excel:
    st.header("Realtime Hardware Usage Logs")
    if st.button("Refresh Log Data"):
        pass # Automatically triggers Streamlit rerun
        
    try:
        df = pd.read_excel(EXCEL_FILE)
        st.dataframe(df.tail(50), width=1000)
        
        if not df.empty:
            st.subheader("Peak Usage Metrics")
            col1, col2, col3 = st.columns(3)
            col1.metric("Peak CPU Load", f"{df['cpu_percent'].max()}%")
            col2.metric("Peak RAM Usage", f"{df['ram_percent'].max()}%")
            col3.metric("Peak GPU Load", f"{df['gpu_load_percent'].max()}%")
            
            st.subheader("Realtime Usage Chart")
            st.line_chart(df[['cpu_percent', 'ram_percent', 'gpu_load_percent']].tail(100))
    except Exception as e:
        st.error(f"Error reading Excel: {e}. Make sure you started tracking from the sidebar!")

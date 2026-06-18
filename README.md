# Multi-Search & Design API

An AI-powered interior design backend that combines **Stable Diffusion XL generative pipelines** with an intelligent **furniture sourcing engine** for the Egyptian market.

Built for a mobile app (primary client) with a local Streamlit interface for development testing.

---

## Architecture Overview

```
Mobile App / Test UI
        │  HTTP  (X-API-Key header)
        ▼
┌─────────────────────────────────┐
│      FastAPI Backend (port 8000) │
│                                 │
│  /validate          ──► IntelligenceService (VLM validation)
│  /generate/redesign ──► GenerationService  (SDXL + ControlNet + LoRA)
│  /generate/scratch  ──► GenerationService  (SDXL base + LoRA)
│  /generate/inpaint  ──► GenerationService  (SDXL inpainting pipeline)
│  /generate/enhance  ──► PostProcessingService (img2img refiner)
│  /analyze/detect   ──► DetectionService   (YOLOe-26n + VLM classes)
│  /source/item      ──► SourcingService    (search → rank → scrape)
│  /tasks/{id}       ──► DatabaseManager    (SQLite task store)
│  /download/{file}  ──► FileResponse       (secure, path-traversal-safe)
└─────────────────────────────────┘
        │
   ┌────┴────────────────┐
   │  Core Services      │
   │  ─────────────────  │
   │  LocalLLM           │  Ollama (Qwen3-VL 4B)
   │  ModelManager       │  Singleton: SDXL pipelines, ControlNet, YOLO
   │  DatabaseManager    │  SQLite at data/db/multi_search.db
   └─────────────────────┘
```

### Generation Pipeline

| Mode | Endpoint | Under the Hood |
|------|----------|---------------|
| Room Redesign | `POST /generate/redesign` | SDXL + ControlNet Union (canny) + LoRA restyle |
| From Scratch | `POST /generate/scratch` | SDXL base + LoRA + optional IP-Adapter |
| Inpainting | `POST /generate/inpaint` | SDXL Inpainting + Gaussian mask feathering |
| Enhance | `POST /generate/enhance` | SDXL Img2Img refiner at 0.3 strength |

### Sourcing Pipeline

```
detect → enrich attributes (VLM) → visual search (Google Lens via Cloudinary)
       + text search (Serper EG) → rank top 3 (multimodal LLM) → scrape prices
```

---

## Quick Start

### 1. Prerequisites

| Requirement | Minimum |
|-------------|---------|
| GPU VRAM | 16 GB (for all pipelines warm-loaded) |
| Python | 3.13+ |
| CUDA | 12.x |
| Disk | ~15 GB for model weights |

Install [uv](https://github.com/astral-sh/uv) for fast, reproducible installs:
```bash
pip install uv
```

### 2. Install dependencies

```bash
cd multi_search
uv sync          # runtime deps
uv sync --dev    # + dev/test tools
```

### 3. Configure environment

```bash
cp .env.example .env
```

Fill in `.env` with your API keys (see [Configuration](#configuration) below).

> **API Key:** Leave `API_KEY=` empty on the first run. The server auto-generates a secure key, saves it to `.env`, and logs it prominently at startup. Copy it for your mobile app.

### 4. Download model weights

```bash
# SDXL base (fp16 variant, ~7 GB)
python -c "
from diffusers import StableDiffusionXLPipeline
StableDiffusionXLPipeline.from_pretrained(
    'stabilityai/stable-diffusion-xl-base-1.0',
    torch_dtype=import('torch').float16,
    use_safetensors=True, variant='fp16'
)
"

# SDXL Inpainting (~7 GB)
python -c "
from diffusers import StableDiffusionXLInpaintPipeline
StableDiffusionXLInpaintPipeline.from_pretrained(
    'diffusers/stable-diffusion-xl-1.0-inpainting-0.1',
    torch_dtype=import('torch').float16
)
"

# ControlNet Union (~4 GB)
python -c "
from diffusers import ControlNetUnionModel
ControlNetUnionModel.from_pretrained('xinsir/controlnet-union-sdxl-1.0', torch_dtype=import('torch').float16)
"
```

YOLO detector and LoRA weights are expected at:
```
weights/yoloe-26n-seg.pt
lora/<style_name>/checkpoint-XXX/   (or as configured in LORA_DIR)
```

### 5. Start the API

```bash
make run-backend
# or
uv run uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

On first startup you will see:
```
============================================================
  AUTO-GENERATED API KEY
  <your-32-char-key-here>
============================================================
```

Save this key — your mobile app needs it in every request header.

### 6. (Optional) Run local test UI

```bash
make run-frontend
# opens Streamlit at http://localhost:8501
```

The Streamlit UI connects to `localhost:8000` and bypasses the API key check automatically (`DEV_BYPASS_LOCALHOST_AUTH=true` by default).

---

## Configuration

All settings are loaded from the `.env` file. See [`.env.example`](.env.example) for the full reference.

| Variable | Required | Description |
|----------|----------|-------------|
| `GOOGLE_API_KEY` | Yes | Gemini cloud fallback LLM |
| `SERPER_KEY` | Yes | Google Shopping / web search |
| `SERPAPI_KEY` | Yes | Google Lens visual search |
| `CLOUDINARY_CLOUD_NAME` | Yes | Image hosting for Google Lens |
| `CLOUDINARY_API_KEY` | Yes | Cloudinary credentials |
| `CLOUDINARY_API_SECRET` | Yes | Cloudinary credentials |
| `API_KEY` | Auto | Auth key (auto-generated on first run) |
| `DEV_BYPASS_LOCALHOST_AUTH` | No | `true` = skip auth for localhost (default: true) |
| `LORA_DIR` | No | Path to LoRA weights (default: `<project>/lora`) |
| `OUTPUT_RETENTION_DAYS` | No | Days before outputs are auto-deleted (default: 7) |

---

## API Reference

All endpoints require the header:
```
X-API-Key: <your-key>
```
*(Skipped automatically for localhost when `DEV_BYPASS_LOCALHOST_AUTH=true`.)*

### Validate Image
```
POST /validate
Content-Type: multipart/form-data

image: <file>
```
Returns `ValidationResponse` — whether the image is a suitable interior space.

---

### Redesign Room
```
POST /generate/redesign
Content-Type: multipart/form-data

image:     <file>           # room photo
style:     "bohemian"       # bohemian | coastal | rustic | mid-century modern | traditional
room_type: "living room"
is_empty:  false            # true if the room has no/little furniture
```
Returns `{ task_id, status, negative_prompt }`. Poll `/tasks/{task_id}` for result.

---

### Generate From Scratch
```
POST /generate/scratch
Content-Type: multipart/form-data

prompt:       "A luxurious coastal bedroom"
style:        "coastal"
room_type:    "bedroom"
aspect_ratio: "landscape"   # landscape | portrait | square
project_id:   <optional uuid>
style_image:  <optional file>   # IP-Adapter reference image
```

---

### Inpaint
```
POST /generate/inpaint
Content-Type: multipart/form-data

image:           <file>     # full room image
mask:            <file>     # grayscale mask (white = regenerate)
prompt:          "a cozy velvet armchair"
negative_prompt: <optional>
```

---

### Enhance (High-Res)
```
POST /generate/enhance?task_id=<id>&prompt=<text>
```

---

### Detect Items
```
POST /analyze/detect
Content-Type: multipart/form-data

image: <file>
```
Returns `DetectionResponse` — list of detected `FurnitureItem`s with bounding boxes and `crop_path`.

---

### Source Item
```
POST /source/item
Content-Type: multipart/form-data

item_id:   <id from detect>
label:     "sofa"
bbox_json: "[x0, y0, x1, y1]"
crop_path: <crop_path from detect response>
```
Returns `SourcingResponse` — enriched item with top 3 purchase links.

---

### Task Status
```
GET /tasks/{task_id}
```
Returns task record with:
- `status`: `queued` | `processing` | `completed` | `failed`
- `download_url`: direct URL to fetch the result image (e.g. `/download/inpaint_xxx.png`)
- `output_image_path`: server-side path (for reference)
- `error`: error message if failed

---

### Download File
```
GET /download/{filename}
```
Serves generated images and crops. The filename must be the bare filename returned by other endpoints — no path components allowed.

---

### Download Project ZIP
```
GET /download/project/{task_id}
```
Returns a ZIP archive of all images associated with a project ID.

---

### History
```
GET /history?limit=20
```

---

## Mobile App Integration

1. **On first launch**, get your API key from the server logs (or re-read from `.env`).
2. **Set header** `X-API-Key: <key>` on every request.
3. **Task polling pattern:**
   ```
   POST /generate/redesign  →  { task_id }
   loop:
     GET /tasks/{task_id}   →  { status, download_url }
     if status == "completed": break
     wait 3–5 seconds
   GET /download/<filename> →  binary image data
   ```
4. **CORS** is enabled for all origins — no additional config needed for mobile HTTP clients.

---

## Development

```bash
# Lint
make lint

# Format
make format

# Unit tests (no GPU required)
uv run pytest tests/test_utils.py -v

# Inpaint test suite (GPU)
python scripts/run_inpaint_tests.py

# Inpaint test suite (mock / CI, no GPU)
python scripts/run_inpaint_tests.py --mock

# Performance monitor
python scripts/monitor_performance.py --interval 5
```

---

## Local LLM Setup (Ollama)

```bash
./setup_local.sh        # pulls qwen3-vl:4b (~4.5 GB)
ollama serve            # start the local inference server
make run-backend        # start the API
```

The local Ollama model (Qwen3-VL 4B) is used for VLM and LLM tasks. Make sure Ollama is running and the model is pulled.

---

## Data Directory Layout

```
data/
  db/          ← SQLite database (git-ignored)
  outputs/     ← Generated images (auto-pruned after OUTPUT_RETENTION_DAYS)
  crops/       ← Detection crop images (git-ignored)
  temp/        ← Ephemeral uploads (auto-cleaned on startup)
  test_mask/   ← Test suite artefacts (git-ignored)
weights/
  yoloe-26n-seg.pt
  mobileclip2_b.ts
lora/
  bohemian/
  coastal/
  ...
```

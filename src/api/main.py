"""
Multi-Search & Design API
FastAPI backend serving the mobile app and Streamlit test UI.
"""

import asyncio
import logging
import os
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from typing import Optional
import httpx
import requests as _req
import threading

from fastapi import Depends, FastAPI, Form, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image

from src.api.schemas import (
    DetectionResponse,
    FurnitureItem,
    SourcingResponse,
    ValidationResponse,
    ScratchRequest,
    FullHomeRequest,
    RedesignRequest,
    InpaintRequest,
    DetectRequest,
    SourceItemRequest,
    SourceImageRequest,
)
from src.core.auth import load_or_create_api_key, set_active_key, verify_api_key
from src.core.config import settings, cloudinary_ready
from src.core.database import db_manager
from src.core.model_manager import model_manager
from src.services.detection import DetectionService
from src.services.generation import GenerationService
from src.services.intelligence import IntelligenceService
from src.services.post_processing import PostProcessingService
from src.services.sourcing import SourcingService

# ---------------------------------------------------------------------------
# Logging — single configuration point for the whole application
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("multi_search.api")


# ---------------------------------------------------------------------------
# Startup / shutdown lifecycle
# ---------------------------------------------------------------------------


def _cleanup_stale_temp_files() -> None:
    """Remove orphaned temp files from previous crashed requests (older than 1 h)."""
    cutoff = datetime.now() - timedelta(hours=1)
    temp_dir = settings.temp_dir
    if not temp_dir.exists():
        return
    for f in temp_dir.iterdir():
        if f.is_file() and datetime.fromtimestamp(f.stat().st_mtime) < cutoff:
            try:
                f.unlink()
                logger.info("Removed stale temp file: %s", f)
            except OSError:
                pass


async def _background_cleanup_loop():
    """Periodically clean up stale temporary files."""
    while True:
        await asyncio.sleep(3600)
        logger.info("Running background cleanup task...")
        _cleanup_stale_temp_files()


async def _warmup_ollama():
    """Pre-warm Ollama model into VRAM at startup. Runs once, non-blocking."""

    def _ping():
        try:
            logger.info("Pre-warming Ollama (%s) into VRAM…", settings.local_model_name)
            _req.post(
                f"{settings.ollama_base_url}/api/generate",
                json={
                    "model": settings.local_model_name,
                    "prompt": "hi",
                    "keep_alive": -1,
                    "stream": False,
                },
                timeout=600,
            )
            logger.info("Ollama model warm and pinned in VRAM.")
        except Exception as e:
            logger.warning("Ollama pre-warm failed (non-fatal): %s", e)

    threading.Thread(target=_ping, daemon=True).start()


async def _ollama_keepalive_loop():
    """Ping Ollama every 30 minutes to prevent model eviction."""
    import requests as _req

    while True:
        await asyncio.sleep(1800)
        try:
            _req.post(
                f"{settings.ollama_base_url}/api/generate",
                json={
                    "model": settings.local_model_name,
                    "prompt": "",
                    "keep_alive": -1,
                    "stream": False,
                },
                timeout=10,
            )
            logger.debug("Ollama keepalive ping sent.")
        except Exception:
            pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan — replaces the deprecated @app.on_event('startup')."""
    settings.ensure_dirs()
    key = load_or_create_api_key()
    set_active_key(key)

    _cleanup_stale_temp_files()

    db_manager.fail_stuck_tasks()
    logger.info("Checked for and recovered stuck tasks.")

    await _warmup_ollama()

    cleanup_task = asyncio.create_task(_background_cleanup_loop())
    keepalive_task = asyncio.create_task(_ollama_keepalive_loop())

    yield

    cleanup_task.cancel()
    keepalive_task.cancel()
    for t in [cleanup_task, keepalive_task]:
        try:
            await t
        except asyncio.CancelledError:
            pass


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Multi-Search & Design API",
    version="1.0.0",
    description="Interior design generation and furniture sourcing API.",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*", "X-API-Key"],
)

# ---------------------------------------------------------------------------
# Shared service instances (single IntelligenceService → single LLM client)
# ---------------------------------------------------------------------------
intel_service = IntelligenceService()
gen_service = GenerationService()
detect_service = DetectionService(intel_service=intel_service)
source_service = SourcingService(intel_service=intel_service)
post_service = PostProcessingService()


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------


def _download_from_url(url: str, suffix: str = ".jpg") -> str:
    """Download an image from a URL to the temp directory and return its path."""
    import httpx

    settings.temp_dir.mkdir(parents=True, exist_ok=True)
    dest = str(settings.temp_dir / f"tmp_{uuid.uuid4().hex}{suffix}")
    try:
        with httpx.stream("GET", url, follow_redirects=True) as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_bytes():
                    f.write(chunk)
    except Exception as e:
        logger.error("Failed to download image from %s: %s", url, e)
        raise HTTPException(
            status_code=400, detail="Failed to download image from URL."
        )
    return dest


def _remove(*paths: Optional[str]) -> None:
    """Safely remove one or more files."""
    for p in paths:
        if p and os.path.exists(p):
            try:
                os.remove(p)
            except OSError:
                pass


def _task_response(task: dict) -> dict:
    """
    Enrich a raw DB task record for API responses.
    """
    if not task:
        return task
    if task.get("type") == "full_home":
        metadata = task.get("metadata", {})
        task["room_images"] = metadata.pop("room_images", {})
    return task


def _validate_crop_path(crop_path: str) -> str:
    """
    Ensure the client-supplied crop_path is a valid Cloudinary URL.
    """
    if not crop_path or not crop_path.startswith("http"):
        raise HTTPException(
            status_code=400, detail="crop_path must be a valid Cloudinary URL."
        )
    return crop_path


def _crop_url(crop_path: Optional[str]) -> Optional[str]:
    """Convert a server-side crop path to a client-usable download URL."""
    return crop_path


# ---------------------------------------------------------------------------
# Endpoints — Health (no auth required — used by load balancers & monitors)
# ---------------------------------------------------------------------------


@app.get("/health", tags=["Health"])
async def health_check():
    """
    Server health probe.
    Returns 200 when the API is ready to serve requests.
    Used by Docker/k8s liveness & readiness probes and uptime monitors.
    """
    ollama_ok = False
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.get("http://localhost:11434/", timeout=2.0)
            ollama_ok = resp.status_code == 200
    except Exception:
        ollama_ok = False

    return {
        "status": "healthy",
        "version": "1.0.0",
        "ollama": "ready" if ollama_ok else "unavailable",
        "models": {
            "sdxl": model_manager.sdxl_pipe is not None
            or model_manager.base_pipe is not None,
            "inpaint": model_manager.inpaint_pipe is not None,
            "yolo": model_manager.detector is not None,
        },
        "cloudinary": cloudinary_ready,
    }


# ---------------------------------------------------------------------------
# Endpoints — Generation
# ---------------------------------------------------------------------------


# INTERNAL USE ONLY: Not exposed to frontend.
@app.post(
    "/validate",
    response_model=ValidationResponse,
    dependencies=[Depends(verify_api_key)],
)
async def validate_image(image_url: str = Form(...)):
    """Validate whether an uploaded image is a suitable interior space."""
    temp_path = _download_from_url(image_url)
    try:
        return intel_service.validate_room(temp_path)
    finally:
        _remove(temp_path)


@app.post("/generate/redesign", dependencies=[Depends(verify_api_key)])
async def api_redesign_room(
    background_tasks: BackgroundTasks,
    request: RedesignRequest,
):
    """
    Redesign a room in a given style.
    The style transfer is driven entirely by LoRA weights + ControlNet.
    """
    task_id = str(uuid.uuid4())
    temp_path = _download_from_url(request.image_url)

    db_manager.create_task(
        task_id=task_id,
        task_type="redesign",
        status="queued",
        input_image_path=temp_path,
        metadata={"style": request.style},
    )

    def run_gen():
        try:
            db_manager.update_task(task_id, status="processing")

            # VLM safety check
            validation = intel_service.validate_room(temp_path)
            if not validation.is_valid:
                raise ValueError(f"Image validation failed: {validation.reason}")

            # Use empty room type to avoid room-type misclassification and false negative prompt exclusions
            neg_prompt = intel_service.generate_negative_prompt(request.style, "")
            db_manager.update_task(
                task_id,
                negative_prompt=neg_prompt,
                metadata={
                    "style": request.style,
                    "detected_room_type": validation.room_type,
                },
            )

            # ControlNet scale is locked at a stable 0.8 (is_empty = False) to keep room layout exact
            output_path = gen_service.redesign_room(
                image_path=temp_path,
                style_name=request.style,
                negative_prompt=neg_prompt,
                is_empty=False,
            )
            db_manager.update_task(
                task_id, status="completed", output_image_path=output_path
            )
        except Exception as e:
            logger.error("Redesign generation failed: %s", e)
            db_manager.update_task(task_id, status="failed", error=str(e))
        finally:
            _remove(temp_path)

    background_tasks.add_task(run_gen)
    return {"task_id": task_id, "status": "queued"}


@app.post("/generate/scratch", dependencies=[Depends(verify_api_key)])
async def api_generate_scratch(
    background_tasks: BackgroundTasks,
    request: ScratchRequest,
):
    """Generate a brand-new room from scratch (Studio Mode)."""
    task_id = str(uuid.uuid4())

    db_manager.create_task(
        task_id=task_id,
        task_type="scratch",
        status="queued",
        metadata={"aspect_ratio": request.aspect_ratio},
    )

    temp_style_path: Optional[str] = None
    if request.style_image_url:
        temp_style_path = _download_from_url(request.style_image_url)

    def run_scratch(style_path: Optional[str]):
        try:
            db_manager.update_task(task_id, status="processing")
            # Run prompt refinement inside the background task (safe & non-blocking!)
            refined_prompt, neg_prompt = intel_service.refine_design_prompt(
                request.prompt, request.style, request.room_type
            )
            final_neg_prompt = (
                request.negative_prompt if request.negative_prompt else neg_prompt
            )
            db_manager.update_task(
                task_id, refined_prompt=refined_prompt, negative_prompt=final_neg_prompt
            )

            ip_adapter_image = None
            if style_path and os.path.exists(style_path):
                ip_adapter_image = Image.open(style_path).convert("RGB")

            output_path = gen_service.generate_from_scratch(
                prompt=refined_prompt,
                style_name=request.style,
                room_type=request.room_type,
                aspect_ratio=request.aspect_ratio,
                ip_adapter_image=ip_adapter_image,
                negative_prompt=final_neg_prompt,
            )
            db_manager.update_task(
                task_id, status="completed", output_image_path=output_path
            )
        except Exception as e:
            logger.error("Scratch generation failed: %s", e)
            db_manager.update_task(task_id, status="failed", error=str(e))
        finally:
            _remove(style_path)

    background_tasks.add_task(run_scratch, temp_style_path)
    return {
        "task_id": task_id,
        "status": "queued",
    }


@app.post("/generate/full-home", dependencies=[Depends(verify_api_key)])
async def api_generate_full_home(
    background_tasks: BackgroundTasks,
    request: FullHomeRequest,
):
    """Generate designs for a list of room types with a shared style (Full Home Mode)."""
    task_id = str(uuid.uuid4())

    db_manager.create_task(
        task_id=task_id,
        task_type="full_home",
        status="queued",
        metadata={
            "aspect_ratio": request.aspect_ratio,
            "room_types": request.room_types,
        },
    )

    temp_style_path: Optional[str] = None
    if request.style_image_url:
        temp_style_path = _download_from_url(request.style_image_url)

    def run_full_home(style_path: Optional[str]):
        try:
            db_manager.update_task(task_id, status="processing")

            # ── Phase 1: Batch all LLM prompt refinements BEFORE GPU starts ──────
            # Each refine_design_prompt() call blocks on Ollama for ~3-5s.
            # Running them inside the GPU loop caused the GPU to idle between
            # every room. We pre-compute all prompts here so the GPU loop
            # below is pure compute with no LLM blocking in between.
            logger.info("Full Home: pre-computing prompts for %d rooms…", len(request.room_types))
            room_prompts: dict[str, tuple[str, str]] = {}
            for room in request.room_types:
                room_clean = room.strip()
                if not room_clean:
                    continue
                base_prompt = f"A beautiful design of a {room_clean}"
                refined_prompt, neg_prompt = intel_service.refine_design_prompt(
                    base_prompt, request.style, room_clean
                )
                final_neg_prompt = (
                    request.negative_prompt if request.negative_prompt else neg_prompt
                )
                room_prompts[room_clean] = (refined_prompt, final_neg_prompt)
            logger.info("Full Home: all %d prompts ready, starting GPU generation.", len(room_prompts))

            # Pre-load pipeline and LoRA once before the GPU loop
            gen_service.prepare_for_generation(request.style)

            # ── Phase 2: GPU generation loop — pure compute, no LLM calls ────────
            room_images = {}

            for room_clean, (refined_prompt, final_neg_prompt) in room_prompts.items():
                try:
                    ip_adapter_image = None
                    if style_path and os.path.exists(style_path):
                        ip_adapter_image = Image.open(style_path).convert("RGB")

                    output_path = gen_service.generate_from_scratch(
                        prompt=refined_prompt,
                        style_name=request.style,
                        room_type=room_clean,
                        aspect_ratio=request.aspect_ratio,
                        ip_adapter_image=ip_adapter_image,
                        negative_prompt=final_neg_prompt,
                    )
                    if output_path:
                        room_images[room_clean] = output_path
                except Exception as e:
                    logger.error("Failed to generate room %s: %s", room_clean, e)
                    raise e

            # Save final results in metadata
            db_manager.update_task(
                task_id,
                status="completed",
                metadata={
                    "aspect_ratio": request.aspect_ratio,
                    "room_types": request.room_types,
                    "room_images": room_images,
                },
            )
        except Exception as e:
            logger.error("Full home generation failed: %s", e)
            db_manager.update_task(task_id, status="failed", error=str(e))
        finally:
            _remove(style_path)

    background_tasks.add_task(run_full_home, temp_style_path)
    return {
        "task_id": task_id,
        "status": "queued",
    }


@app.post("/generate/inpaint", dependencies=[Depends(verify_api_key)])
async def api_inpaint_image(
    background_tasks: BackgroundTasks,
    request: InpaintRequest,
):
    """Inpaint a masked region of an image with operation-aware parameters."""
    task_id = str(uuid.uuid4())
    temp_img_path = _download_from_url(request.image_url)
    temp_mask_path = _download_from_url(request.mask_url, suffix=".png")

    db_manager.create_task(
        task_id=task_id,
        task_type="inpaint",
        input_image_path=temp_img_path,
        refined_prompt=request.prompt,
        negative_prompt=request.negative_prompt,
        metadata={"operation_mode": request.operation_mode},
    )

    def run_inpaint():
        try:
            db_manager.update_task(task_id, status="processing")
            output_path = gen_service.inpaint(
                image_path=temp_img_path,
                mask_path=temp_mask_path,
                prompt=request.prompt,
                negative_prompt=request.negative_prompt,
                operation_mode=request.operation_mode,
            )
            db_manager.update_task(
                task_id, status="completed", output_image_path=output_path
            )
        except Exception as e:
            logger.error("Inpainting task failed: %s", e)
            db_manager.update_task(task_id, status="failed", error=str(e))
        finally:
            _remove(temp_img_path, temp_mask_path)

    background_tasks.add_task(run_inpaint)
    return {
        "task_id": task_id,
        "status": "queued",
        "prompt": request.prompt,
        "operation_mode": request.operation_mode,
    }


# INTERNAL USE ONLY: Not exposed to frontend.
@app.post("/generate/enhance", dependencies=[Depends(verify_api_key)])
async def api_enhance_image(
    background_tasks: BackgroundTasks,
    task_id: str = Form(...),
    prompt: str = Form(...),
):
    """Manually trigger a high-res enhancement for a completed task."""
    task = db_manager.get_task(task_id)
    if not task or not task.get("output_image_path"):
        raise HTTPException(status_code=404, detail="Image not found for this task.")

    image_path = task["output_image_path"]

    def run_enhance():
        try:
            db_manager.update_task(task_id, status="processing")
            enhanced_path = post_service.upscale_image(image_path, prompt)
            db_manager.update_task(
                task_id, status="completed", output_image_path=enhanced_path
            )
        except Exception as e:
            logger.error("Enhancement failed: %s", e)
            db_manager.update_task(task_id, status="failed", error=str(e))

    background_tasks.add_task(run_enhance)
    return {"status": "processing", "task_id": task_id}


# ---------------------------------------------------------------------------
# Endpoints — Detection & Sourcing
# ---------------------------------------------------------------------------


@app.post(
    "/analyze/detect",
    response_model=DetectionResponse,
    dependencies=[Depends(verify_api_key)],
)
async def api_detect_items(request: DetectRequest):
    """Detect furniture items in an uploaded room photo."""
    temp_path = _download_from_url(request.image_url)
    try:
        items = detect_service.detect_clickable_items(temp_path)
        for item in items:
            item.crop_url = _crop_url(item.crop_path)
        return {"items": items}
    finally:
        _remove(temp_path)


@app.post(
    "/source/item",
    response_model=SourcingResponse,
    dependencies=[Depends(verify_api_key)],
)
async def api_source_item(request: SourceItemRequest):
    """
    Find purchase links for a detected furniture item.
    """
    bbox = request.bbox_json
    # Security: validate crop_path is within the expected crops directory
    safe_crop_path = _validate_crop_path(request.crop_path)

    item = FurnitureItem(
        id=request.item_id,
        label=request.label,
        box=bbox,
        crop_path=safe_crop_path,
        crop_url=_crop_url(safe_crop_path),
        confidence=1.0,
    )

    result = source_service.source_item(item)
    if result is None:
        raise HTTPException(
            status_code=404, detail="No sourcing results found for this item."
        )
    result["top_matches"] = result["top_matches"][:2]
    return result


@app.post("/source/image", dependencies=[Depends(verify_api_key)])
async def api_source_image_batch(
    background_tasks: BackgroundTasks,
    request: SourceImageRequest,
):
    """
    Detect all furniture items in an uploaded photo and automatically
    source purchase links for every item in parallel.
    Returns a task ID for polling.
    """
    task_id = str(uuid.uuid4())
    temp_path = _download_from_url(request.image_url)

    db_manager.create_task(
        task_id=task_id, task_type="batch_sourcing", input_image_path=temp_path
    )

    def run_batch_sourcing():
        try:
            db_manager.update_task(task_id, status="processing")

            items = detect_service.detect_clickable_items(temp_path)

            for item in items:
                item.crop_url = _crop_url(item.crop_path)

            if not items:
                db_manager.update_task(
                    task_id, status="completed", metadata={"sourcing_results": []}
                )
                return

            results = source_service.source_all_items_parallel(items)

            serializable = []
            for r in results:
                if r is None:
                    continue
                item_obj = r.get("item")
                top_matches = r.get("top_matches", [])
                serializable.append(
                    {
                        "item": item_obj.model_dump()
                        if hasattr(item_obj, "model_dump")
                        else dict(item_obj),
                        "top_matches": [
                            m.model_dump() if hasattr(m, "model_dump") else dict(m)
                            for m in top_matches
                        ],
                    }
                )

            db_manager.update_task(
                task_id, status="completed", metadata={"sourcing_results": serializable}
            )
            logger.info("Batch sourcing stored %d results.", len(serializable))
        except Exception as e:
            logger.error("Batch sourcing failed: %s", e)
            db_manager.update_task(task_id, status="failed", error=str(e))
        finally:
            _remove(temp_path)

    background_tasks.add_task(run_batch_sourcing)
    return {"task_id": task_id, "status": "queued"}


# ---------------------------------------------------------------------------
# Endpoints — Task Management
# ---------------------------------------------------------------------------


@app.get("/tasks/{task_id}", dependencies=[Depends(verify_api_key)])
async def get_task_status(task_id: str):
    """Poll the status of a background generation task."""
    task = db_manager.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found.")
    return _task_response(task)


# INTERNAL USE ONLY: Not exposed to frontend.
@app.get("/history", dependencies=[Depends(verify_api_key)])
async def get_history(limit: int = 20):
    """Return the most recent generation tasks."""
    tasks = db_manager.get_all_tasks(limit)
    return [_task_response(t) for t in tasks]


# ---------------------------------------------------------------------------
# Endpoints — File Download
# ---------------------------------------------------------------------------


# INTERNAL USE ONLY: Not exposed to frontend.
@app.get("/download/{filename}", dependencies=[Depends(verify_api_key)])
async def download_file(filename: str):
    """
    Download a generated image or crop by filename.

    The filename must not contain path separators — only the bare filename
    returned by the generation or detection endpoints is accepted.
    """
    safe_name = os.path.basename(filename)
    if safe_name != filename or not safe_name:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    candidate = settings.temp_dir / safe_name
    if candidate.resolve().parent == settings.temp_dir.resolve() and candidate.exists():
        return FileResponse(str(candidate))

    raise HTTPException(status_code=404, detail="File not found.")

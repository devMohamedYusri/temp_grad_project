import uuid
import logging
import os

import cv2
import numpy as np
import torch
from PIL import Image, ImageFilter

import io
import cloudinary.uploader

from src.core.model_manager import model_manager
from src.core.config import settings, cloudinary_ready
from src.core.utils import limit_prompt_tokens

logger = logging.getLogger("multi_search.services.generation")

# ---------------------------------------------------------------------------
# Style → LoRA path mapping (single source of truth)
# ---------------------------------------------------------------------------
STYLE_MAP: dict[str, str] = {
    "bohemian": "bohemian/boho-best-loss",
    "coastal": "coastal/checkpoint-350",
    "rustic": "rustic/checkpoint-250",
    "mid century modern": "mid_century_modern/checkpoint-375",
    "mid-century modern": "mid_century_modern/checkpoint-375",
    "traditional": "traditional/checkpoint-375",
}


class GenerationService:
    def __init__(self):
        self.device = settings.device
        # Cache the from_pipe() pipeline wrapper per LoRA name.
        # from_pipe() shares all VRAM weights but the Python wrapper object
        # and scheduler config are rebuilt every call — caching saves 1-2s
        # per room in Full Home mode where style (and therefore LoRA) is fixed.
        self._cached_scratch_pipe = None
        self._cached_scratch_lora: str | None = None

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _prepare_image(self, image: Image.Image, max_dim: int = 1024) -> Image.Image:
        """Resize image to native model resolution while preserving aspect ratio."""
        w, h = image.size
        aspect_ratio = w / h

        if w > h:
            new_w = max_dim
            new_h = int(max_dim / aspect_ratio)
        else:
            new_h = max_dim
            new_w = int(max_dim * aspect_ratio)

        new_w = (new_w // 8) * 8
        new_h = (new_h // 8) * 8

        logger.info(
            "Resizing image from %dx%d → %dx%d (AR: %.2f)",
            w,
            h,
            new_w,
            new_h,
            aspect_ratio,
        )
        return image.resize((new_w, new_h), Image.LANCZOS)

    @staticmethod
    def _get_ip_adapter_args(ip_adapter_image: Image.Image | None) -> tuple:
        """
        Return (ip_scale, ip_image) for the pipeline call.

        IMPORTANT: Once IP-Adapter is loaded into the UNet, the UNet config has
        encoder_hid_dim_type='ip_image_proj', which means image_embeds MUST be
        present in every pipeline call — even when we don't want style transfer.
        When no reference image is provided, we pass a tiny black dummy image with
        scale=0.0 so the UNet gets the required tensor but it contributes nothing.
        """
        if ip_adapter_image is not None:
            return settings.ip_adapter_scale, ip_adapter_image
        return 0.0, Image.new("RGB", (64, 64), (0, 0, 0))

    @staticmethod
    def _save_output(image: Image.Image, prefix: str) -> str:
        """Upload generated image to Cloudinary and return the URL, or save to tmp if Cloudinary fails."""
        if cloudinary_ready:
            try:
                buf = io.BytesIO()
                image.save(buf, format="PNG")
                buf.seek(0)
                result = cloudinary.uploader.upload(
                    buf,
                    folder="multi_search/generations",
                    resource_type="image",
                    format="png",
                )
                url = result.get("secure_url")
                logger.info("Generation hosted on Cloudinary: %s", url)
                return url
            except Exception as e:
                logger.warning("Cloudinary upload failed: %s. Falling back to tmp.", e)

        # Fallback to local temp directory if Cloudinary fails or isn't configured
        settings.temp_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{prefix}_{uuid.uuid4().hex[:12]}.png"
        output_path = str(settings.temp_dir / filename)
        image.save(output_path)
        return output_path

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def prepare_for_generation(self, style_name: str):
        """Pre-load pipeline and LoRA sequentially to avoid race conditions in concurrent threads."""
        lora_path = STYLE_MAP.get(style_name.lower().strip(), style_name)
        model_manager.load_sdxl_base_pipeline()
        model_manager.load_lora(lora_path)

    def redesign_room(
        self,
        image_path: str,
        style_name: str,
        negative_prompt: str | None = None,
        ip_adapter_image: Image.Image | None = None,
        is_empty: bool = False,
    ) -> str:
        """
        Full room redesign using SDXL + ControlNet + LoRA (restyle mode).
        No text prompt is used — the style transfer is driven entirely by the
        LoRA weights and the canny-edge ControlNet conditioning.
        """
        logger.info(
            "Redesigning room with style '%s' (restyle / no-prompt mode)…", style_name
        )

        lora_path = STYLE_MAP.get(style_name.lower().strip(), style_name)

        shared_pipe = model_manager.load_sdxl_controlnet_pipeline()
        model_manager.load_lora(lora_path)

        from diffusers import StableDiffusionXLControlNetUnionPipeline

        pipe = StableDiffusionXLControlNetUnionPipeline.from_pipe(shared_pipe)
        pipe.scheduler = pipe.scheduler.__class__.from_config(pipe.scheduler.config)

        init_image = Image.open(image_path).convert("RGB")
        original_size = init_image.size
        init_image = self._prepare_image(init_image)

        # Canny edge map for structural conditioning
        image_np = np.array(init_image)
        image_np = cv2.Canny(image_np, 100, 200)
        image_np = np.stack([image_np] * 3, axis=2)
        control_image = Image.fromarray(image_np)

        # Dynamic seed for visual variety
        random_seed = int.from_bytes(os.urandom(4), "big")
        logger.info("Dynamic seed for redesign: %d", random_seed)
        generator = torch.Generator(device=self.device).manual_seed(random_seed)

        # Smart ControlNet scale: lower for empty rooms to allow furniture hallucination
        c_scale = 0.6 if is_empty else 0.8
        logger.info("ControlNet scale: %.1f (is_empty=%s)", c_scale, is_empty)

        ip_scale, ip_image = self._get_ip_adapter_args(ip_adapter_image)
        pipe.set_ip_adapter_scale(ip_scale)
        # Always pass ip_adapter_image: once IP-Adapter is loaded the UNet requires
        # image_embeds on every call. Scale=0.0 + dummy image = zero contribution.
        output = pipe(
            prompt="",
            negative_prompt=negative_prompt or settings.default_negative_prompt,
            control_image=control_image,
            controlnet_conditioning_scale=c_scale,
            control_mode=0,
            num_inference_steps=30,
            generator=generator,
            ip_adapter_image=ip_image,
        ).images[0]

        output = output.resize(original_size, Image.LANCZOS)
        result = self._save_output(output, "redesign")
        torch.cuda.empty_cache()
        return result

    def generate_from_scratch(
        self,
        prompt: str,
        style_name: str,
        room_type: str,
        aspect_ratio: str = "landscape",
        ip_adapter_image: Image.Image | None = None,
        negative_prompt: str | None = None,
    ) -> str:
        """Generate a brand-new room design from scratch (Studio Mode)."""
        logger.info(
            "Generating new '%s' from scratch (style: %s)…", room_type, style_name
        )

        lora_path = STYLE_MAP.get(style_name.lower().strip(), style_name)
        shared_pipe = model_manager.load_sdxl_base_pipeline()
        model_manager.load_lora(lora_path)

        # Reuse cached pipeline wrapper if the LoRA hasn't changed.
        # from_pipe() + scheduler rebuild costs 1-2s per call; in Full Home
        # mode all rooms share the same style so we only pay this once.
        if self._cached_scratch_pipe is None or self._cached_scratch_lora != lora_path:
            from diffusers import StableDiffusionXLPipeline
            pipe = StableDiffusionXLPipeline.from_pipe(shared_pipe)
            pipe.scheduler = pipe.scheduler.__class__.from_config(pipe.scheduler.config)
            self._cached_scratch_pipe = pipe
            self._cached_scratch_lora = lora_path
            logger.info("Scratch pipe (re)built for lora: %s", lora_path)
        else:
            pipe = self._cached_scratch_pipe
            logger.info("Reusing cached scratch pipe for lora: %s", lora_path)

        dims = {
            "landscape": (1216, 832),
            "portrait": (832, 1216),
            "square": (1024, 1024),
        }
        width, height = dims.get(aspect_ratio.lower(), (1216, 832))

        prompt = limit_prompt_tokens(prompt)

        random_seed = int.from_bytes(os.urandom(4), "big")
        logger.info("Dynamic seed for scratch generation: %d", random_seed)
        generator = torch.Generator(device=self.device).manual_seed(random_seed)

        if ip_adapter_image is not None:
            # Dynamically lower scale for non-primary rooms to prevent layout leaks
            scale = (
                0.55 if room_type.lower().strip() in {"bedroom", "living room"} else 0.4
            )
            logger.info("IP-Adapter scale: %.2f for room_type: %s", scale, room_type)
        else:
            scale = 0.0
        pipe.set_ip_adapter_scale(scale)

        ip_scale, ip_image = self._get_ip_adapter_args(ip_adapter_image)
        # Always pass ip_adapter_image: once IP-Adapter is loaded the UNet requires
        # image_embeds on every call. Scale=0.0 + dummy image = zero contribution.
        output = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt or settings.default_negative_prompt,
            width=width,
            height=height,
            num_inference_steps=39,
            generator=generator,
            ip_adapter_image=ip_image,
        ).images[0]

        prefix = f"scratch_{room_type.replace(' ', '_').lower()}"
        result = self._save_output(output, prefix)
        torch.cuda.empty_cache()
        return result

    def inpaint(
        self,
        image_path: str,
        mask_path: str,
        prompt: str,
        negative_prompt: str | None = None,
        ip_adapter_image: Image.Image | None = None,
        operation_mode: str = "edit",  # "edit"|"add"|"remove"|"replace"|"color"
    ) -> str:
        """
        Inpaint a masked region.

        Operation-aware parameters:
        ─────────────────────────────────────────────────────────────────────
        • remove  → low strength (0.80): preserve surroundings, fill with bg
        • edit    → medium strength (0.92): modify existing object
        • color   → medium-high strength (0.90): recolor, keep shape
        • add     → high strength (0.98): generate a brand-new object
        • replace → high strength (0.99): fully replace with different object
        ─────────────────────────────────────────────────────────────────────
        """
        logger.info(
            "Running inpainting on %s | mode=%s | mask=%s",
            image_path,
            operation_mode,
            mask_path,
        )

        # ── Operation-mode tuning ──────────────────────────────────────────
        mode = operation_mode.lower().strip()
        params = {
            "remove": {"strength": 0.80, "guidance_scale": 7.5, "steps": 30},
            "edit": {"strength": 0.92, "guidance_scale": 10.0, "steps": 40},
            "color": {"strength": 0.90, "guidance_scale": 10.0, "steps": 35},
            "add": {"strength": 0.98, "guidance_scale": 12.0, "steps": 45},
            "replace": {"strength": 0.99, "guidance_scale": 12.0, "steps": 45},
        }.get(mode, {"strength": 0.92, "guidance_scale": 10.0, "steps": 40})

        strength = params["strength"]
        guidance_scale = params["guidance_scale"]
        num_steps = params["steps"]

        # ── Prompt enrichment ─────────────────────────────────────────────
        # Append photorealism boosters so SDXL renders a crisp, real object
        quality_suffix = (
            ", photorealistic, ultra high detail, professional interior photography, "
            "natural lighting, sharp focus, 8k resolution"
        )
        enriched_prompt = limit_prompt_tokens(prompt + quality_suffix, max_words=70)
        logger.info("Inpaint prompt: %s", enriched_prompt)

        # ── Pipeline & images ─────────────────────────────────────────────
        shared_pipe = model_manager.load_sdxl_inpaint_pipeline()
        # Inpainting never uses LoRA (style transfer is not the goal here)
        model_manager.unload_lora()

        from diffusers import StableDiffusionXLInpaintPipeline

        pipe = StableDiffusionXLInpaintPipeline.from_pipe(shared_pipe)
        pipe.scheduler = pipe.scheduler.__class__.from_config(pipe.scheduler.config)

        init_image = Image.open(image_path).convert("RGB")
        original_size = init_image.size
        init_image = self._prepare_image(init_image)

        # Mask: pre-process to force non-white pixels (like room background or alpha) to black
        mask_raw = Image.open(mask_path).convert("RGB")
        mask_arr = np.array(mask_raw)
        r, g, b = mask_arr[:, :, 0], mask_arr[:, :, 1], mask_arr[:, :, 2]
        # Any pixel that is white-ish (all channels > 230) is the user's paint stroke (edit area)
        white_pixels = (r > 230) & (g > 230) & (b > 230)

        # Build binary mask
        mask_bin = np.zeros(white_pixels.shape, dtype=np.uint8)
        mask_bin[white_pixels] = 255

        mask_image = Image.fromarray(mask_bin, mode="L")
        mask_image = mask_image.resize(init_image.size, Image.LANCZOS)
        # For add/replace use sharper mask edges so the new object has a crisp boundary
        blur_r = 4 if mode in ("add", "replace") else 12
        mask_image = mask_image.filter(ImageFilter.GaussianBlur(radius=blur_r))

        random_seed = int.from_bytes(os.urandom(4), "big")
        logger.info(
            "Inpaint seed=%d | strength=%.2f | guidance=%.1f | steps=%d",
            random_seed,
            strength,
            guidance_scale,
            num_steps,
        )
        generator = torch.Generator(device=self.device).manual_seed(random_seed)

        neg = negative_prompt or (
            "blurry, out of focus, grainy, noisy, cartoon, anime, 3d render, cgi, "
            "watermark, text, deformed, distorted, low quality, bad anatomy, "
            "duplicate, extra objects, floating, unrealistic shadows"
        )

        ip_scale, ip_image = self._get_ip_adapter_args(ip_adapter_image)
        pipe.set_ip_adapter_scale(ip_scale)
        # Always pass ip_adapter_image: once IP-Adapter is loaded the UNet requires
        # image_embeds on every call. Scale=0.0 + dummy image = zero contribution.
        output = pipe(
            prompt=enriched_prompt,
            negative_prompt=neg,
            image=init_image,
            mask_image=mask_image,
            num_inference_steps=num_steps,
            strength=strength,
            guidance_scale=guidance_scale,
            generator=generator,
            ip_adapter_image=ip_image,
            padding_mask_crop=32,
        ).images[0]

        output = output.resize(original_size, Image.LANCZOS)
        result = self._save_output(output, f"inpaint_{mode}")
        torch.cuda.empty_cache()
        return result

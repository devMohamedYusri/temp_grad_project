import threading
import torch

from diffusers import (
    StableDiffusionXLControlNetUnionPipeline,
    ControlNetUnionModel,
    StableDiffusionXLImg2ImgPipeline,
    StableDiffusionXLPipeline,
    StableDiffusionXLInpaintPipeline,
)
from ultralytics import YOLO
from src.core.config import settings
import logging
import os

logger = logging.getLogger("multi_search.model_manager")


class ModelManager:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ModelManager, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        self.device = torch.device(
            settings.device if torch.cuda.is_available() else "cpu"
        )
        self.base_model_path = settings.sdxl_base_model

        self.sdxl_pipe = None

        self.img2img_pipe = None
        self.base_pipe = None
        self.inpaint_pipe = None

        self.controlnet_union = None
        self.detector = None

        self.active_lora = None
        self.loaded_ip_adapter_pipes = set()

        # Serialise GPU inference so concurrent API requests don't fragment VRAM
        self.inference_lock = threading.Lock()

        self._initialized = True

    def initialize_all_models(self):
        """
        Pre-load all models into GPU VRAM for maximum performance (Warm Load).
        Enforces strict component sharing to minimize memory footprint.

        VRAM strategy
        ─────────────
        • ControlNet Union + SDXL base UNet/VAE/encoders are loaded ONCE into
          sdxl_pipe.  All other pipeline variants (img2img, base, inpaint) are
          created via from_pipe() which reuses those weights without copying.
        • IP-Adapter is loaded once into sdxl_pipe; from_pipe() siblings share
          the same underlying UNet so they inherit it automatically.
        • torch.cuda.empty_cache() is called after the bulk load to release any
          CUDA allocator bookkeeping memory before inference starts.
        """
        logger.info("Initializing 'Warm Load' of all models into GPU...")

        self.load_detector()
        self.load_controlnets()
        self.load_sdxl_controlnet_pipeline()  # loads UNet + VAE + encoders + CN
        self.load_img2img_pipeline()  # from_pipe — shares all weights
        self.load_sdxl_base_pipeline()  # from_pipe — shares all weights
        self.load_sdxl_inpaint_pipeline()  # from_pipe — shares all weights

        # IP-Adapter only needs to be loaded once; from_pipe() pipelines share
        # the same UNet state, so the weights are available to all of them.
        if (
            self.sdxl_pipe is not None
            and id(self.sdxl_pipe) not in self.loaded_ip_adapter_pipes
        ):
            self.load_ip_adapter(self.sdxl_pipe)

        torch.cuda.empty_cache()
        logger.info("All models warm-loaded into GPU. Ready for high-speed inference.")

    def load_detector(self):
        """Load the YOLO detector into GPU."""
        if self.detector is None:
            logger.info(f"Loading detector: {settings.yolo_model}")
            self.detector = YOLO(settings.yolo_model).to(self.device)
        return self.detector

    def load_controlnets(self):
        """Load the unified ControlNet Union model into GPU."""
        if self.controlnet_union is None:
            logger.info("Loading ControlNet Union...")
            self.controlnet_union = ControlNetUnionModel.from_pretrained(
                settings.controlnet_union_model,
                torch_dtype=torch.float16,
            ).to(self.device)
            torch.cuda.empty_cache()

    def load_sdxl_controlnet_pipeline(self):
        """Load the main SDXL + ControlNet pipeline (owns all shared weights)."""
        if self.sdxl_pipe is None:
            self.load_controlnets()
            logger.info("Loading SDXL ControlNet Union Pipeline...")
            self.sdxl_pipe = StableDiffusionXLControlNetUnionPipeline.from_pretrained(
                self.base_model_path,
                controlnet=self.controlnet_union,
                torch_dtype=torch.float16,
                use_safetensors=True,
                variant="fp16",
                local_files_only=settings.local_files_only,
            ).to(self.device)
            # Using PyTorch 2.0 SDPA automatically; no VAE slicing to speed up decoding
            # IP-Adapter is loaded here only; all from_pipe() siblings share UNet weights
            self.load_ip_adapter(self.sdxl_pipe)
            torch.cuda.empty_cache()

        return self.sdxl_pipe

    def load_img2img_pipeline(self):
        """Load the SDXL Img2Img pipeline using shared components (no extra VRAM)."""
        if self.img2img_pipe is None:
            if self.sdxl_pipe is None:
                self.load_sdxl_controlnet_pipeline()
            logger.info("Creating Img2Img Pipeline from shared components...")
            self.img2img_pipe = StableDiffusionXLImg2ImgPipeline.from_pipe(
                self.sdxl_pipe
            )
            # Using PyTorch 2.0 SDPA
            # IP-Adapter already loaded into shared UNet via sdxl_pipe — no reload needed
        return self.img2img_pipe

    def load_sdxl_base_pipeline(self):
        """Load the base SDXL Text-to-Image pipeline using shared components (no extra VRAM)."""
        if self.base_pipe is None:
            if self.sdxl_pipe is None:
                self.load_sdxl_controlnet_pipeline()
            logger.info("Creating Base Pipeline from shared components...")
            self.base_pipe = StableDiffusionXLPipeline.from_pipe(self.sdxl_pipe)
            # Using PyTorch 2.0 SDPA
            # IP-Adapter already loaded into shared UNet via sdxl_pipe — no reload needed
        return self.base_pipe

    def load_sdxl_inpaint_pipeline(self):
        """
        Load the SDXL Inpainting pipeline using shared components (no extra VRAM).

        Previously this used from_pretrained() which loaded a second full copy of
        the UNet, VAE, and text encoders (~7 GB extra). Using from_pipe() instead
        reuses all weights from sdxl_pipe — the inpaint-specific scheduler config
        and masking logic are applied without duplicating any tensors in VRAM.
        """
        if self.inpaint_pipe is None:
            if self.sdxl_pipe is None:
                self.load_sdxl_controlnet_pipeline()
            logger.info(
                "Creating Inpaint Pipeline from shared components (from_pipe)..."
            )
            self.inpaint_pipe = StableDiffusionXLInpaintPipeline.from_pipe(
                self.sdxl_pipe
            )
            # Using PyTorch 2.0 SDPA
            # IP-Adapter already loaded into shared UNet via sdxl_pipe — no reload needed
            torch.cuda.empty_cache()
        return self.inpaint_pipe

    def load_lora(self, lora_name: str):
        """Dynamically load LoRA weights into the shared components."""
        if self.sdxl_pipe is None:
            self.load_sdxl_controlnet_pipeline()

        # All pipes share the same UNet/Text Encoder if using from_pipe,
        # so loading into sdxl_pipe affects all.
        lora_path = os.path.join(settings.lora_dir, lora_name)
        adapter_name = lora_name.replace("/", "_").replace("\\", "_")

        if self.active_lora == adapter_name:
            return

        logger.info(f"Loading LoRA: {adapter_name}")
        try:
            # load_lora_weights handles the merging into the shared UNet
            self.sdxl_pipe.unload_lora_weights()
            self.sdxl_pipe.load_lora_weights(lora_path, torch_dtype=torch.float16)
            # Force target precision and device across all stateful components
            self.sdxl_pipe.unet.to(device=self.device, dtype=torch.float16)
            if hasattr(self.sdxl_pipe, "text_encoder") and self.sdxl_pipe.text_encoder:
                self.sdxl_pipe.text_encoder.to(device=self.device, dtype=torch.float16)
            if (
                hasattr(self.sdxl_pipe, "text_encoder_2")
                and self.sdxl_pipe.text_encoder_2
            ):
                self.sdxl_pipe.text_encoder_2.to(
                    device=self.device, dtype=torch.float16
                )
            self.active_lora = adapter_name
        except Exception as e:
            logger.error(f"LoRA Load Error: {e}")
            self.unload_lora()

    def unload_lora(self):
        """Unload LoRA weights from the shared UNet."""
        if self.active_lora:
            logger.info(f"Unloading LoRA: {self.active_lora}")
            if self.sdxl_pipe:
                self.sdxl_pipe.unload_lora_weights()
            self.active_lora = None

    def load_ip_adapter(self, pipe):
        """Pre-load IP-Adapter into the pipeline instance."""
        pipe_id = id(pipe)
        if pipe_id not in self.loaded_ip_adapter_pipes:
            logger.info(f"Loading IP-Adapter into pipeline {pipe_id}...")
            try:
                pipe.load_ip_adapter(
                    settings.ip_adapter_model_id,
                    subfolder=settings.ip_adapter_sub_folder,
                    weight_name=settings.ip_adapter_weight_name,
                )
                pipe.set_ip_adapter_scale(settings.ip_adapter_scale)
                self.loaded_ip_adapter_pipes.add(pipe_id)
            except Exception as e:
                logger.error(f"IP-Adapter Load Error: {e}")
        return pipe


# Global instance
model_manager = ModelManager()

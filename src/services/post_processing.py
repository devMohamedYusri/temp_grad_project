import logging

import torch
from PIL import Image

from src.core.model_manager import model_manager
from src.core.config import settings
from src.services.generation import GenerationService

logger = logging.getLogger("multi_search.services.post_processing")


class PostProcessingService:
    def __init__(self):
        self.device = settings.device

    def upscale_image(
        self, image_path: str, prompt: str, negative_prompt: str = None
    ) -> str:
        """
        Upscale / refine an image using SDXL Img2Img as a refiner pass.
        Uses the shared IP-Adapter helper to avoid the duplicated dummy-image pattern.
        """
        logger.info("Upscaling/Refining image: %s", image_path)

        shared_pipe = model_manager.load_img2img_pipeline()

        from diffusers import StableDiffusionXLImg2ImgPipeline

        pipe = StableDiffusionXLImg2ImgPipeline.from_pipe(shared_pipe)
        pipe.scheduler = pipe.scheduler.__class__.from_config(pipe.scheduler.config)

        init_image = Image.open(image_path).convert("RGB")
        upscaled_size = (int(init_image.width * 1.5), int(init_image.height * 1.5))
        init_image = init_image.resize(upscaled_size, Image.LANCZOS)

        generator = torch.Generator(device=self.device).manual_seed(42)

        # IP-Adapter is warm-loaded but not needed here — use the shared helper
        ip_scale, ip_image = GenerationService._get_ip_adapter_args(None)
        pipe.set_ip_adapter_scale(ip_scale)

        output = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt or settings.default_negative_prompt,
            image=init_image,
            strength=0.3,
            num_inference_steps=20,
            generator=generator,
            ip_adapter_image=ip_image,
        ).images[0]

        return GenerationService._save_output(output, "upscaled")

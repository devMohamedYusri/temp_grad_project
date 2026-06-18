import io
import uuid
import logging
import time
from typing import Optional

from PIL import Image
import cloudinary.uploader

from src.api.schemas import FurnitureItem
from src.core.config import settings, cloudinary_ready
from src.services.intelligence import IntelligenceService
from src.core.model_manager import model_manager

logger = logging.getLogger("multi_search.services.detection")


class DetectionService:
    def __init__(self, intel_service: Optional[IntelligenceService] = None):
        # Accept a shared IntelligenceService instance (dependency injection).
        self.intel = intel_service or IntelligenceService()
        try:
            self.model = model_manager.load_detector()
        except Exception as e:
            logger.error("Failed to load detector via model_manager: %s", e)
            self.model = None

    def detect_clickable_items(self, image_path: str) -> list[FurnitureItem]:
        """Detect items, deduplicate repeats, and return unique FurnitureItem objects."""
        logger.info("Analysing image for clickable items: %s", image_path)
        with open(image_path, "rb") as f:
            image_bytes = f.read()

        # 1. Get dynamic classes from LLM
        classes, source = self.intel.get_custom_classes(image_path)

        # 2. Detect and crop
        items = self.detect_and_crop(image_bytes, classes)
        logger.info("YOLO detected %d raw items", len(items))

        # 3. VLM deduplication — remove repeated furniture of the same type
        if len(items) > 1:
            items = self.intel.deduplicate_detected_items(items)
            logger.info("After dedup: %d unique items to source", len(items))

        return items

    def detect_and_crop(
        self, image_bytes: bytes, classes: list[str]
    ) -> list[FurnitureItem]:
        """Perform object detection and save crops to disk."""
        if not self.model:
            logger.error("YOLO model not initialised.")
            return []

        if not classes:
            logger.info("No classes provided; skipping detection.")
            return []

        image = Image.open(io.BytesIO(image_bytes))

        self.model.set_classes(classes, self.model.get_text_pe(classes))
        results = self.model.predict(image)

        furniture_items = []
        if not (results and len(results) > 0):
            return []

        result = results[0]
        settings.temp_dir.mkdir(parents=True, exist_ok=True)

        for i, box in enumerate(result.boxes):
            conf = float(box.conf[0])
            if conf < 0.05:
                continue

            cls_id = int(box.cls[0])
            label = result.names[cls_id]
            xyxy = box.xyxy[0].tolist()

            item_id = uuid.uuid4().hex[:8]
            crop = image.crop(xyxy)
            if crop.mode in ("RGBA", "P"):
                crop = crop.convert("RGB")

            crop_filename = f"crop_{i}_{int(time.time())}.jpg"
            crop_path = str(settings.temp_dir / crop_filename)
            crop.save(crop_path)

            final_crop_url = crop_path
            if cloudinary_ready:
                try:
                    upload_result = cloudinary.uploader.upload(
                        crop_path,
                        folder="multi_search/crops",
                        resource_type="image",
                    )
                    final_crop_url = upload_result.get("secure_url", crop_path)
                except Exception as e:
                    logger.warning("Failed to upload crop to Cloudinary: %s", e)

            furniture_items.append(
                FurnitureItem(
                    id=item_id,
                    label=label,
                    box=xyxy,
                    confidence=conf,
                    crop_path=final_crop_url,
                )
            )
            logger.info("Captured: %s (%.2f) at %s", label, conf, final_crop_url)

        return furniture_items

import json
import logging
import os
import base64
from typing import List, Tuple

from langchain_core.messages import HumanMessage

from src.core.config import settings
from src.core.utils import get_llm_text, get_llm
from src.api.schemas import FurnitureItem, ValidationResponse

logger = logging.getLogger("multi_search.services.intelligence")

# ---------------------------------------------------------------------------
# Global static negative prompts — one per style, no LLM call needed.
# Each entry suppresses: SDXL artifacts, style-breaking elements, wrong room
# furniture, low quality, unrealistic renders, and cartoon aesthetics.
# ---------------------------------------------------------------------------
_BASE_QUALITY_NEG = (
    "blurry, out of focus, grainy, noisy, pixelated, jpeg artifacts, compression artifacts, "
    "watermark, text, signature, logo, overexposed, underexposed, washed out, flat lighting, "
    "cartoon, anime, illustration, drawing, painting, sketch, 3d render, cgi, unrealistic, "
    "doll house, miniature, toy, distorted proportions, bad anatomy, deformed, mutated, "
    "extra limbs, missing furniture, floating objects, clutter, messy, dirty, broken, damaged, "
    "low quality, worst quality, low resolution, ugly, bad composition, cropped, cut off"
)

_STYLE_NEG: dict = {
    "bohemian": (
        f"{_BASE_QUALITY_NEG}, "
        "modern minimalist, industrial, brutalist, stark white walls, chrome, glass, steel, "
        "corporate office, clinical, cold, sterile, monochromatic, formal, rigid symmetry, "
        "bedroom furniture in living room, kitchen appliances, bathroom fixtures"
    ),
    "coastal": (
        f"{_BASE_QUALITY_NEG}, "
        "dark gothic, industrial, rustic cabin, heavy wood, fur, plaid, bold dark colors, "
        "velvet curtains, ornate carvings, antique dark furniture, fireplace stone, wrought iron, "
        "bedroom furniture in kitchen, bathroom fixtures in living room, office furniture"
    ),
    "rustic": (
        f"{_BASE_QUALITY_NEG}, "
        "ultra modern, minimalist, sleek glass, chrome, stainless steel, neon lights, "
        "plastic furniture, contemporary abstract art, white gloss cabinets, futuristic, "
        "bathroom fixtures in living room, kitchen appliances in bedroom, office equipment"
    ),
    "mid century modern": (
        f"{_BASE_QUALITY_NEG}, "
        "baroque, ornate, victorian, heavy drapes, floral patterns, antique furniture, "
        "rustic wood beams, stone walls, farmhouse, bohemian clutter, overly decorative, "
        "contemporary grey sofa, bathroom fixtures, kitchen appliances in wrong rooms"
    ),
    "traditional": (
        f"{_BASE_QUALITY_NEG}, "
        "industrial, minimalist, scandinavian bare walls, concrete, exposed pipes, "
        "modern plastic furniture, neon, futuristic, casual clutter, bean bag chairs, "
        "ikea-style flat pack, bohemian rugs, coastal driftwood, bathroom in bedroom"
    ),
}

# Room-specific furniture exclusions applied on top of style negatives
_ROOM_EXCL: dict = {
    "dining room": "bed, headboard, nightstand, wardrobe, shower, bathtub, toilet, sink, sofa, armchair",
    "kitchen": "bed, headboard, sofa, armchair, nightstand, wardrobe, shower, bathtub, toilet, dining table",
    "bathroom": "bed, headboard, kitchen stove, oven, refrigerator, dining table, sofa, desk, wardrobe",
    "bedroom": "kitchen stove, oven, refrigerator, sink, toilet, shower, bathtub, dining table",
    "living room": "bed, headboard, shower, bathtub, toilet, kitchen stove, oven, refrigerator",
    "home office": "bed, shower, bathtub, toilet, kitchen stove, oven, refrigerator, dining table",
    "hallway": "bed, shower, bathtub, toilet, kitchen stove, oven, refrigerator",
    "sunroom": "bed, shower, bathtub, toilet, kitchen stove, oven, refrigerator",
    "nursery": "kitchen stove, oven, refrigerator, shower, bathtub, toilet, wine rack, bar",
}


class IntelligenceService:
    def __init__(self):
        self.llm = get_llm()
        self.clip_model = None
        self.clip_preprocess = None
        self.device = settings.device

    def _load_clip(self):
        if self.clip_model is None:
            import clip

            self.clip_model, self.clip_preprocess = clip.load(
                "ViT-B/32", device=self.device
            )
            self.clip_model.eval()
        return self.clip_model, self.clip_preprocess

    def _encode_image(self, path: str) -> str:
        if path.startswith("http"):
            import httpx

            resp = httpx.get(path, timeout=10.0)
            resp.raise_for_status()
            return base64.b64encode(resp.content).decode("utf-8")
        with open(path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode("utf-8")

    def validate_room(self, image_path: str) -> ValidationResponse:
        """Validate if an image is suitable for redesigning."""
        system_prompt = settings.prompts.generation_validator
        b64_image = self._encode_image(image_path)

        logger.info("Validating image %s for generation…", image_path)

        content = [
            {"type": "text", "text": system_prompt},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64_image}"},
            },
        ]

        try:
            response = self.llm.invoke([HumanMessage(content=content)])
            content_text = get_llm_text(response.content)
            text = content_text.replace("```json", "").replace("```", "").strip()
            data = json.loads(text)
            return ValidationResponse(**data)
        except Exception as e:
            logger.error("Validation failed: %s. Falling back to valid.", e)
            return ValidationResponse(
                is_valid=True,
                reason="VLM offline fallback",
                room_type="unknown",
                is_empty=False,
            )

    def generate_negative_prompt(self, style: str, room_type: str) -> str:
        """
        Return a comprehensive static negative prompt for the given style and room type.
        No LLM call — purely dictionary lookup for speed and consistency.
        """
        style_key = style.lower().strip()
        room_key = room_type.lower().strip()

        # Pick closest style key (fallback to base quality neg)
        neg = _STYLE_NEG.get(style_key, _BASE_QUALITY_NEG)

        # Append room-specific furniture exclusions
        excl = _ROOM_EXCL.get(room_key)
        if excl:
            neg = f"{neg}, {excl}"

        logger.info(
            "Static negative prompt resolved for style='%s' room='%s' (%d chars)",
            style,
            room_type,
            len(neg),
        )
        return neg

    def refine_design_prompt(
        self, user_prompt: str, style: str, room_type: str
    ) -> Tuple[str, str]:
        """
        Refine a simple user prompt into a detailed SDXL prompt (1 LLM call),
        then look up the static negative prompt (0 LLM calls).
        """
        trigger_word = f"style_{style.lower()}"
        prompt = settings.prompts.prompt_refiner.format(
            user_prompt=user_prompt,
            style=style,
            room_type=room_type,
            trigger_word=trigger_word,
        )

        logger.info("Refining prompt for style %s… (1 LLM call)", style)
        try:
            response = self.llm.invoke(prompt)
            content_text = get_llm_text(response.content)
            refined = content_text.strip()
        except Exception as e:
            logger.warning("Prompt refinement failed: %s. Using fallback prompt.", e)
            # High-quality fallback design prompt that respects style and room type
            refined = f"A beautiful design of a {room_type} in {style} style, {trigger_word}, highly detailed, professional photography, natural lighting"

        neg_prompt = self.generate_negative_prompt(style, room_type)  # zero LLM cost
        return refined, neg_prompt

    def extract_attributes(self, item: FurnitureItem) -> Tuple[FurnitureItem, str]:
        """Analyse the crop image and return enriched structured attributes."""
        if not item.crop_path:
            logger.warning("No crop path for item %s", item.label)
            item.search_keywords = [item.label]
            return item, "None"

        b64_image = self._encode_image(item.crop_path)
        msg = HumanMessage(
            content=[
                {"type": "text", "text": settings.prompts.attribute_extractor},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64_image}"},
                },
            ]
        )

        source = "Unknown"
        try:
            response = self.llm.invoke([msg])
            source = response.additional_kwargs.get("model_source", "Unknown")
            content_text = get_llm_text(response.content)
            text = content_text.replace("```json", "").replace("```", "").strip()
            data = json.loads(text)

            item.detected_category = data.get("detected_category")
            item.style = data.get("style")
            item.material = data.get("material")
            item.color_name = data.get("color_name")
            item.color_hex = data.get("color_hex")
            item.era = data.get("era")
            item.search_keywords = data.get("search_keywords", [item.label])

            logger.info(
                "Enriched %s: category=%s, style=%s [via %s]",
                item.label,
                item.detected_category,
                item.style,
                source,
            )
        except Exception as e:
            logger.warning("Attribute extraction failed for %s: %s", item.label, e)
            item.search_keywords = [item.label]

        return item, source

    def extract_attributes_batch(self, items: List[FurnitureItem]) -> List[Tuple[FurnitureItem, str]]:
        """Analyse the crop images in batch and return enriched structured attributes."""
        valid_items = []
        content = [{"type": "text", "text": settings.prompts.attribute_extractor_batch}]
        
        for item in items:
            if not item.crop_path:
                logger.warning("No crop path for item %s", item.label)
                item.search_keywords = [item.label]
                continue
            
            b64_image = self._encode_image(item.crop_path)
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64_image}"},
            })
            valid_items.append(item)

        if not valid_items:
            return [(item, "None") for item in items]

        msg = HumanMessage(content=content)

        source = "Unknown"
        try:
            response = self.llm.invoke([msg])
            source = response.additional_kwargs.get("model_source", "Unknown")
            content_text = get_llm_text(response.content)
            text = content_text.replace("```json", "").replace("```", "").strip()
            data = json.loads(text)

            if isinstance(data, list) and len(data) == len(valid_items):
                for i, item_data in enumerate(data):
                    item = valid_items[i]
                    item.detected_category = item_data.get("detected_category")
                    item.style = item_data.get("style")
                    item.material = item_data.get("material")
                    item.color_name = item_data.get("color_name")
                    item.color_hex = item_data.get("color_hex")
                    item.era = item_data.get("era")
                    item.search_keywords = item_data.get("search_keywords", [item.label])
                    
                    logger.info(
                        "Enriched batch item %s: category=%s, style=%s [via %s]",
                        item.label,
                        item.detected_category,
                        item.style,
                        source,
                    )
            else:
                logger.warning("Batch extraction returned mismatched list length (expected %d, got %d).", len(valid_items), len(data) if isinstance(data, list) else 0)
                for item in valid_items:
                    item.search_keywords = [item.label]
                    
        except Exception as e:
            logger.warning("Batch attribute extraction failed: %s", e)
            for item in valid_items:
                item.search_keywords = [item.label]

        # Return all items with their sources
        return [(item, source) for item in items]

    def get_custom_classes(self, image_path: str) -> Tuple[List[str], str]:
        """Use VLM to suggest custom labels for detection."""
        b64_image = self._encode_image(image_path)
        msg = HumanMessage(
            content=[
                {"type": "text", "text": settings.prompts.dynamic_classes},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64_image}"},
                },
            ]
        )

        source = "Unknown"
        try:
            response = self.llm.invoke([msg])
            source = response.additional_kwargs.get("model_source", "Unknown")
            content_text = get_llm_text(response.content)
            text = content_text.replace("```json", "").replace("```", "").strip()
            data = json.loads(text)
            return data.get("suggested_classes", []), source
        except Exception as e:
            logger.error("Class suggestion failed: %s", e)
            return [
                "furniture",
                "chair",
                "sofa",
                "table",
                "lamp",
                "rug",
                "cabinet",
                "painting",
                "vase",
                "pillow",
                "mirror",
                "bookshelf",
                "curtain",
                "plant",
                "bed",
                "sideboard",
            ], source

    def deduplicate_detected_items(
        self, items: List[FurnitureItem]
    ) -> List[FurnitureItem]:
        """
        Use CLIP ViT-B/32 to deduplicate visually identical detected items.

        For items of the same label, we extract their crop image embeddings and
        compute pairwise cosine similarities. If similarity is > 0.88, we only keep
        the one with higher detection confidence.
        """
        if len(items) <= 1:
            return items

        logger.info(
            "Deduplicating %d detected items via CLIP visual similarity…", len(items)
        )

        try:
            import torch
            from PIL import Image

            model, preprocess = self._load_clip()

            # Prepare images that exist
            valid_items = []
            image_tensors = []
            for item in items:
                # Resolve local files correctly
                crop_path = item.crop_path
                if (
                    crop_path
                    and not crop_path.startswith("http")
                    and os.path.exists(crop_path)
                ):
                    try:
                        img = Image.open(crop_path)
                        img_t = preprocess(img)
                        image_tensors.append(img_t)
                        valid_items.append(item)
                    except Exception as e:
                        logger.warning(
                            "Failed to load crop image %s for deduplication: %s",
                            crop_path,
                            e,
                        )

            if not image_tensors:
                # Fall back to label-based dedup if no image crops can be processed
                return self._label_based_dedup(items)

            # Compute embeddings
            with torch.no_grad():
                batch = torch.stack(image_tensors).to(self.device)
                features = model.encode_image(batch)
                features /= features.norm(dim=-1, keepdim=True)

            # Sort valid items by confidence descending
            sorted_indices = sorted(
                range(len(valid_items)),
                key=lambda k: valid_items[k].confidence,
                reverse=True,
            )

            keep_indices = []
            for idx in sorted_indices:
                item = valid_items[idx]
                duplicate = False
                for kept_idx in keep_indices:
                    kept_item = valid_items[kept_idx]
                    # Only compare items of the same category label
                    if kept_item.label.lower().strip() == item.label.lower().strip():
                        sim = (features[idx] @ features[kept_idx].T).item()
                        if sim > 0.88:
                            duplicate = True
                            logger.info(
                                "Visual duplicate detected: '%s' (conf: %.2f) matches '%s' (conf: %.2f) with similarity %.4f",
                                item.label,
                                item.confidence,
                                kept_item.label,
                                kept_item.confidence,
                                sim,
                            )
                            break
                if not duplicate:
                    keep_indices.append(idx)

            # Preserving original ordering of items
            keep_ids = {valid_items[idx].id for idx in keep_indices}

            valid_ids = {item.id for item in valid_items}
            result = []
            for item in items:
                if item.id in keep_ids or item.id not in valid_ids:
                    result.append(item)

            logger.info(
                "CLIP visual dedup: %d items -> %d unique", len(items), len(result)
            )
            return result

        except Exception as e:
            logger.warning(
                "CLIP visual dedup failed (%s), falling back to label-based.", e
            )
            return self._label_based_dedup(items)

    @staticmethod
    def _label_based_dedup(items: List[FurnitureItem]) -> List[FurnitureItem]:
        """Simple fallback: keep the highest-confidence item per label."""
        seen: dict = {}
        for item in items:
            key = item.label.lower().strip()
            if key not in seen or item.confidence > seen[key].confidence:
                seen[key] = item
        result = list(seen.values())
        logger.info("Label-based dedup: %d items → %d unique", len(items), len(result))
        return result

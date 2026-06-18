import logging
import httpx
from src.api.schemas import FurnitureItem
from src.core.config import settings
from src.core.utils import get_llm

logger = logging.getLogger("multi_search.services.aggregator")


class AggregatorService:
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

    def rank_matches(self, item: FurnitureItem) -> FurnitureItem:
        """Combine and rank results using local CLIP visual/text similarity ranking."""
        all_matches = item.visual_matches + item.text_matches
        if not all_matches:
            logger.info(f"No results to rank for {item.label}")
            item.final_matches = []
            return item

        # 1. Fetch thumbnails concurrently
        def _fetch_image(url):
            try:
                resp = httpx.get(url, timeout=5.0, follow_redirects=True)
                if resp.status_code == 200:
                    from io import BytesIO
                    from PIL import Image

                    return Image.open(BytesIO(resp.content)).convert("RGB")
            except Exception as e:
                logger.warning("Failed to fetch image %s: %s", url, e)
            return None

        import concurrent.futures

        thumbnails = [None] * len(all_matches)
        urls_to_fetch = [
            (i, m.thumbnail) for i, m in enumerate(all_matches) if m.thumbnail
        ]

        if urls_to_fetch:
            max_workers = min(len(urls_to_fetch), 8)
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=max_workers
            ) as executor:
                future_to_index = {
                    executor.submit(_fetch_image, url): i for i, url in urls_to_fetch
                }
                for future in concurrent.futures.as_completed(future_to_index):
                    idx = future_to_index[future]
                    try:
                        img = future.result()
                        if img:
                            thumbnails[idx] = img
                    except Exception as e:
                        logger.warning(
                            "Error fetching thumbnail at index %d: %s", idx, e
                        )

        # 2. Load CLIP model
        try:
            model, preprocess = self._load_clip()
        except Exception as e:
            logger.error(
                "Failed to load CLIP for ranking: %s. Using naive fallback.", e
            )
            item.final_matches = all_matches[:2]
            return item

        import torch
        from PIL import Image
        import os
        import clip

        # 3. Compute Target Embedding
        target_features = None
        target_img = None
        if item.crop_path:
            try:
                if item.crop_path.startswith("http"):
                    target_img = _fetch_image(item.crop_path)
                elif os.path.exists(item.crop_path):
                    target_img = Image.open(item.crop_path).convert("RGB")
            except Exception as e:
                logger.error(
                    "Failed to load target crop image %s: %s", item.crop_path, e
                )

        if target_img:
            try:
                target_tensor = preprocess(target_img).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    target_features = model.encode_image(target_tensor)
                    target_features /= target_features.norm(dim=-1, keepdim=True)
            except Exception as e:
                logger.error("Failed to encode target image with CLIP: %s", e)

        # Fallback to target text embedding if image is missing/failed
        if target_features is None:
            try:
                target_text = f"a {item.color_name or ''} {item.material or ''} {item.style or ''} {item.detected_category or item.label}".strip()
                if not target_text:
                    target_text = item.label
                target_tokens = clip.tokenize([target_text]).to(self.device)
                with torch.no_grad():
                    target_features = model.encode_text(target_tokens)
                    target_features /= target_features.norm(dim=-1, keepdim=True)
            except Exception as e:
                logger.error("Failed to encode target text fallback: %s", e)

        if target_features is None:
            logger.warning(
                "Could not encode target item features. Using naive fallback."
            )
            item.final_matches = all_matches[:2]
            return item

        # 4. Compute Candidate Embeddings and Similarities
        similarities = []
        for i, match in enumerate(all_matches):
            sim = 0.0
            match_features = None
            try:
                # Try image embedding first
                if thumbnails[i]:
                    img_tensor = preprocess(thumbnails[i]).unsqueeze(0).to(self.device)
                    with torch.no_grad():
                        match_features = model.encode_image(img_tensor)
                        match_features /= match_features.norm(dim=-1, keepdim=True)

                # Fallback to text embedding
                if match_features is None:
                    title_words = match.title.split()[:50]
                    clean_title = " ".join(title_words)
                    tokens = clip.tokenize([clean_title]).to(self.device)
                    with torch.no_grad():
                        match_features = model.encode_text(tokens)
                        match_features /= match_features.norm(dim=-1, keepdim=True)

                if match_features is not None:
                    sim = (target_features @ match_features.T).item()
            except Exception as e:
                logger.warning(
                    "Failed to encode candidate %d (%s): %s", i, match.title, e
                )
                sim = 0.0
            similarities.append(sim)

        # 5. Sort and select top 2
        ranked_results = sorted(
            zip(all_matches, similarities), key=lambda x: x[1], reverse=True
        )
        final = [match for match, sim in ranked_results[:2]]
        item.final_matches = final
        logger.info(
            "Visual ranking complete for %s: %d matches selected.",
            item.label,
            len(final),
        )

        return item

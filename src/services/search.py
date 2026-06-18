"""
search.py — Visual and text-based search providers.

Visual search (Google Lens via SerpApi) now uses Cloudinary to host the
crop image instead of the previous third-party litterbox.catbox.moe,
eliminating the data-privacy concern.

Requires these environment variables:
    CLOUDINARY_CLOUD_NAME
    CLOUDINARY_API_KEY
    CLOUDINARY_API_SECRET
"""

import io
import logging
from abc import ABC, abstractmethod
from typing import List, Optional

import cloudinary
import cloudinary.uploader
import httpx
from PIL import Image as PILImage

from src.api.schemas import SourcingResult, FurnitureItem
from src.core.config import settings, cloudinary_ready
from src.core.utils import safe_call

logger = logging.getLogger("multi_search.services.search")


class SearchProvider(ABC):
    @abstractmethod
    def search(self, **kwargs) -> List[SourcingResult]:
        pass


class GoogleLensProvider(SearchProvider):
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or settings.serpapi_key

    def _host_image(self, crop_path: str) -> Optional[str]:
        """
        Upload the crop image to Cloudinary and return a public HTTPS URL.
        The image is tagged so it can be bulk-deleted after a retention window.
        """
        if not crop_path:
            return None
        if crop_path.startswith("http"):
            return crop_path

        if not cloudinary_ready:
            logger.warning(
                "Cloudinary not configured — cannot host image for Google Lens."
            )
            return None

        try:
            img = PILImage.open(crop_path).convert("RGB")
            img.thumbnail((500, 500))
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=75)
            buf.seek(0)

            result = cloudinary.uploader.upload(
                buf,
                folder="multi_search/lens_crops",
                resource_type="image",
                format="jpg",
                tags=["lens_crop", "auto_cleanup"],
            )
            url = result.get("secure_url")
            logger.info("Crop hosted on Cloudinary: %s", url)
            return url
        except Exception as e:
            logger.warning("Cloudinary upload failed: %s", e)
            return None

    def search(self, crop_path: str, **kwargs) -> List[SourcingResult]:
        if not self.api_key:
            logger.warning("SerpApi key missing — visual search disabled.")
            return []

        image_url = self._host_image(crop_path)
        if not image_url:
            return []

        def _fetch():
            with httpx.Client(timeout=30.0) as client:
                response = client.get(
                    "https://serpapi.com/search.json",
                    params={
                        "engine": settings.serpapi_lens_engine,
                        "api_key": self.api_key,
                        "url": image_url,
                        "no_cache": "true",
                    },
                )
                response.raise_for_status()
                return response.json()

        results = safe_call(_fetch)
        if not results or "visual_matches" not in results:
            return []

        matches = []
        for r in results.get("visual_matches", [])[:3]:
            price_val = r.get("price")
            if isinstance(price_val, dict):
                price_val = price_val.get("extracted_value")

            matches.append(
                SourcingResult(
                    title=r.get("title", "Similar Item"),
                    price=str(price_val) if price_val else None,
                    url=r.get("link", ""),
                    source="Google Lens",
                    score=0.8,
                    thumbnail=r.get("thumbnail"),
                )
            )
        return matches


class SerperProvider(SearchProvider):
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or settings.serper_key

    def search(
        self,
        query: str,
        search_type: str = "shopping",
        region: str = "eg",
        **kwargs,
    ) -> List[SourcingResult]:
        if not self.api_key:
            return []

        def _fetch():
            headers = {"X-API-KEY": self.api_key, "Content-Type": "application/json"}
            url = (
                "https://google.serper.dev/shopping"
                if search_type == "shopping"
                else "https://google.serper.dev/search"
            )
            payload = {"q": query, "num": 10, "gl": region}
            if search_type == "shopping":
                payload["type"] = "shopping"

            with httpx.Client(timeout=20.0) as client:
                resp = client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                return resp.json()

        results_json = safe_call(_fetch)
        if not results_json:
            return []

        matches = []
        if search_type == "shopping":
            for r in results_json.get("shopping", [])[:3]:
                matches.append(
                    SourcingResult(
                        title=r.get("title", "Found Item"),
                        price=r.get("price"),
                        url=r.get("link", ""),
                        source=f"Serper Shopping ({region.upper()})",
                        score=0.8,
                        thumbnail=r.get("imageUrl"),
                        details={
                            "retailer": r.get("source"),
                            "delivery": r.get("delivery"),
                        },
                    )
                )
        else:
            for r in results_json.get("organic", [])[:3]:
                matches.append(
                    SourcingResult(
                        title=r.get("title", "Found Item (Organic)"),
                        price="See website",
                        url=r.get("link", ""),
                        source=f"Serper Organic ({region.upper()})",
                        score=0.6,
                        thumbnail=None,
                        details={"snippet": r.get("snippet", "")},
                    )
                )
        return matches


class SearchService:
    def __init__(self):
        self.lens = GoogleLensProvider()
        self.serper = SerperProvider()

    def find_matches(self, item: FurnitureItem) -> FurnitureItem:
        """Perform both visual and text-based search for an item."""
        if item.crop_path:
            item.visual_matches = self.visual_search(item.crop_path)

        category = item.detected_category or item.label
        keywords = item.search_keywords
        item.text_matches = self.text_search(category, keywords)

        return item

    def visual_search(self, crop_path: str) -> List[SourcingResult]:
        return self.lens.search(crop_path=crop_path)

    def text_search(self, category: str, keywords: List[str]) -> List[SourcingResult]:
        site_filters = " OR ".join(
            [f"site:{d}" for d in settings.allowed_egypt_domains]
        )
        query_base = f"{category} {' '.join(keywords[:2])}"
        query = f"{query_base} ({site_filters})"

        logger.info("Text search query: %s", query)

        # Strategy: EG Shopping → EG Organic → US Organic
        results = self.serper.search(query, search_type="shopping", region="eg")
        if not results:
            results = self.serper.search(query, search_type="search", region="eg")
        if not results:
            results = self.serper.search(query, search_type="search", region="us")

        return results

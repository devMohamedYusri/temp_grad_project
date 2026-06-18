from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any


class SourcingResult(BaseModel):
    """Result from a search or scraping task."""

    title: str
    price: Optional[str] = None
    url: str
    source: str
    score: float = 0.0
    thumbnail: Optional[str] = None
    details: Dict[str, Any] = Field(default_factory=dict)


class FurnitureItem(BaseModel):
    """State for a single furniture item extracted from the scene."""

    id: str
    label: str
    box: List[float]
    confidence: float
    crop_path: Optional[str] = Field(default=None, exclude=True)
    crop_url: Optional[str] = None
    detected_category: Optional[str] = None

    style: Optional[str] = None
    material: Optional[str] = None
    color_name: Optional[str] = None
    color_hex: Optional[str] = None
    era: Optional[str] = None
    search_keywords: List[str] = Field(default_factory=list)

    visual_matches: List[SourcingResult] = Field(default_factory=list)
    text_matches: List[SourcingResult] = Field(default_factory=list)
    final_matches: List[SourcingResult] = Field(default_factory=list)


class ValidationResponse(BaseModel):
    is_valid: bool
    reason: str
    room_type: Optional[str] = "unknown"
    is_empty: bool = False


class DetectionResponse(BaseModel):
    items: List[FurnitureItem]


class SourcingResponse(BaseModel):
    item: FurnitureItem
    top_matches: List[SourcingResult]


class ScratchRequest(BaseModel):
    prompt: str
    style: str
    room_type: str
    aspect_ratio: str = "landscape"
    style_image_url: Optional[str] = None
    negative_prompt: Optional[str] = None


class FullHomeRequest(BaseModel):
    room_types: List[str]
    style: str
    aspect_ratio: str = "landscape"
    style_image_url: Optional[str] = None
    negative_prompt: Optional[str] = None


class RedesignRequest(BaseModel):
    image_url: str
    style: str


class InpaintRequest(BaseModel):
    image_url: str
    mask_url: str
    prompt: str
    negative_prompt: Optional[str] = None
    operation_mode: str = "edit"


class DetectRequest(BaseModel):
    image_url: str


class SourceItemRequest(BaseModel):
    item_id: str
    label: str
    bbox_json: List[float]
    crop_path: str


class SourceImageRequest(BaseModel):
    image_url: str

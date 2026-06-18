from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import List, Optional
import cloudinary

# ---------------------------------------------------------------------------
# Project root  (multi_search/)
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class PromptSettings(BaseSettings):
    dynamic_classes: str = """Look closely at this image. Extract all major visible furniture and decor items.
Provide simple, base nouns (1-2 words max) without descriptive adjectives, because these will be fed to an object detector.
Use terms like "cabinet" instead of "dark wooden cabinetry", or "stove" instead of "stainless steel range stove".
Reply ONLY with a JSON object containing a key "suggested_classes" which is a list of strings, nothing else.
Example: {"suggested_classes": ["sofa", "coffee table", "vase", "lamp", "cabinet", "stove", "rug"]}"""

    attribute_extractor: str = """Analyze this image of a detected object (crop).
Provide a detailed description including:
- Detected Category: What is this object? (e.g. Chair, Table, Lamp, Cabinet). Be precise.
- Style: (e.g. Mid-century Modern, Industrial, Boho)
- Material: (e.g. Oak wood, Velvet, Marble)
- Color Name and Hex: (e.g. Navy Blue, #000080)
- Era: (e.g. 1950s, Contemporary)
- 3 Search keywords for finding this exact or identical item online.

Reply ONLY with this JSON schema:
{{
  "detected_category": "...", 
  "style": "...",
  "material": "...",
  "color_name": "...",
  "color_hex": "...",
  "era": "...",
  "search_keywords": ["kw1", "kw2", "kw3"]
}}
"""

    attribute_extractor_batch: str = """Analyze the provided images of detected objects (crops).
Provide a detailed description for EACH image including:
- Detected Category: What is this object? (e.g. Chair, Table, Lamp, Cabinet). Be precise.
- Style: (e.g. Mid-century Modern, Industrial, Boho)
- Material: (e.g. Oak wood, Velvet, Marble)
- Color Name and Hex: (e.g. Navy Blue, #000080)
- Era: (e.g. 1950s, Contemporary)
- 3 Search keywords for finding this exact or identical item online.

Reply ONLY with a JSON list where each object in the list corresponds to an image in the order they were provided.
Example:
[
  {{
    "detected_category": "...", 
    "style": "...",
    "material": "...",
    "color_name": "...",
    "color_hex": "...",
    "era": "...",
    "search_keywords": ["kw1", "kw2", "kw3"]
  }}
]
"""

    generation_validator: str = """Analyze this image of an indoor space.
    Is it an indoor room or space suitable for interior redesign or decoration?
    Any indoor room (furnished, partially furnished, or completely empty with visible walls/floors) is 100% VALID, regardless of any potential room type conversion (e.g. converting a living room to a bedroom).
    Do NOT reject the image due to style or room type conflicts.
    
    Identify if the room is 'empty' (little to no furniture) or 'furnished' (contains multiple furniture items).
    
    Reply ONLY with this JSON schema:
    {
      "is_valid": true/false,
      "reason": "short explanation",
      "room_type": "detected room type",
      "is_empty": true/false
    }
    """

    prompt_refiner: str = """You are an expert interior design prompt engineer for Stable Diffusion XL.
    Your goal is to convert the user's request into a high-quality prompt.
    
    CRITICAL INSTRUCTIONS:
    1. If the user mentions a SPECIFIC OBJECT (e.g. "chair", "table", "lamp") or an action (e.g. "remove", "replace"), prioritize describing that specific change with high detail.
    2. Do NOT add broad descriptions of windows or lighting unless they are necessary for the specific object.
    3. Keep the prompt focused on the items requested while maintaining the overall style.
    4. Technical quality (8k, professional photography, highly detailed) should always be included at the end.
    5. Append the trigger word: {trigger_word}
    6. STRICTLY enforce the specified Style ({style}) and Room Type ({room_type}) in your output prompt. If there is any conflict between the style or room type mentioned in the user's text and these specified parameters, the specified values (Style: {style}, Room Type: {room_type}) MUST completely override and dictate the final prompt layout.
    7. CRITICAL: Keep your final refined prompt highly concise, and ALWAYS keep it under 75 tokens (approx. 50-60 words max) to prevent CLIP tokenizer truncation.

    User Request: {user_prompt}
    Style: {style}
    Room Type: {room_type}

    Reply ONLY with the final refined prompt, no extra text.
    """


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(_PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---------------------------------------------------------------------------
    # Directories (all resolved relative to project root)
    # ---------------------------------------------------------------------------
    data_dir: Path = _PROJECT_ROOT / "data"

    @property
    def temp_dir(self) -> Path:
        return self.data_dir / "temp"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "db" / "multi_search.db"

    # ---------------------------------------------------------------------------
    # Model paths
    # ---------------------------------------------------------------------------
    yolo_model: str = "weights/yoloe-26n-seg.pt"

    # LoRA directory — configurable via env, defaults relative to project root
    lora_dir: str = str(_PROJECT_ROOT / "weights/lora")

    # ---------------------------------------------------------------------------
    # Exchange rate (fixed — adjust manually when needed)
    # ---------------------------------------------------------------------------
    egp_per_usd: float = 54.43

    # ---------------------------------------------------------------------------
    # Allowed Egypt domains for text search
    # ---------------------------------------------------------------------------
    allowed_egypt_domains: List[str] = [
        "homzmart.com",
        "kemitt.com",
        "manzzeli.com",
        "kabbanifurniture.com",
        "ikea.com",
        "hubfurniture.com.eg",
        "ariika.com",
        "designy-egypt.com",
        "glcpaints.com",
    ]

    # ---------------------------------------------------------------------------
    # API Keys — external services
    # ---------------------------------------------------------------------------
    serper_key: Optional[str] = None
    serpapi_key: Optional[str] = None

    # ---------------------------------------------------------------------------
    # Cloudinary — image hosting for Google Lens visual search
    # ---------------------------------------------------------------------------
    cloudinary_cloud_name: Optional[str] = None
    cloudinary_api_key: Optional[str] = None
    cloudinary_api_secret: Optional[str] = None

    # ---------------------------------------------------------------------------
    # API Authentication
    # ---------------------------------------------------------------------------
    # Auto-generated on first startup and persisted to .env.
    # Set to a known value if you want a fixed key.
    api_key: Optional[str] = None

    # Set to False in production (behind a gateway or reverse proxy).
    # When True, requests from 127.0.0.1 / ::1 bypass the API key check
    # so the local Streamlit test UI works without needing the key.
    dev_bypass_localhost_auth: bool = False

    # ---------------------------------------------------------------------------
    # Local LLM settings
    # ---------------------------------------------------------------------------
    ollama_base_url: str = "http://localhost:11434"
    local_model_name: str = "qwen3-vl:4b"

    # ---------------------------------------------------------------------------
    # Generative Models
    # ---------------------------------------------------------------------------
    sdxl_base_model: str = "stabilityai/stable-diffusion-xl-base-1.0"
    sdxl_refiner_model: Optional[str] = None
    controlnet_union_model: str = "xinsir/controlnet-union-sdxl-1.0"
    # Note: inpaint pipeline is built via from_pipe(sdxl_pipe) — no separate checkpoint needed
    device: str = "cuda"
    local_files_only: bool = False

    # ---------------------------------------------------------------------------
    # API Constants
    # ---------------------------------------------------------------------------
    serper_shopping_url: str = "https://google.serper.dev/shopping"
    serpapi_lens_engine: str = "google_lens"

    # ---------------------------------------------------------------------------
    # Prompts
    # ---------------------------------------------------------------------------
    prompts: PromptSettings = PromptSettings()
    default_negative_prompt: str = (
        "blurry, low quality, distorted, watermark, text, grainy, "
        "out of focus, malformed, deformed, lowres, monochrome"
    )

    # ---------------------------------------------------------------------------
    # IP-Adapter Settings
    # ---------------------------------------------------------------------------
    ip_adapter_model_id: str = "h94/IP-Adapter"
    ip_adapter_sub_folder: str = "sdxl_models"
    ip_adapter_weight_name: str = "ip-adapter_sdxl.bin"
    ip_adapter_scale: float = 0.6

    def ensure_dirs(self) -> None:
        """Create all required data directories."""
        for d in [
            self.temp_dir,
            self.db_path.parent,
        ]:
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()


def init_cloudinary():
    if not all(
        [
            settings.cloudinary_cloud_name,
            settings.cloudinary_api_key,
            settings.cloudinary_api_secret,
        ]
    ):
        return False
    cloudinary.config(
        cloud_name=settings.cloudinary_cloud_name,
        api_key=settings.cloudinary_api_key,
        api_secret=settings.cloudinary_api_secret,
        secure=True,
    )
    return True


cloudinary_ready = init_cloudinary()

import re
import base64
import time
import logging
import io
from PIL import Image
from typing import Any, Callable, TypeVar, Optional
from src.core.config import settings

# NOTE: Do NOT call logging.basicConfig() here.
# Root logger configuration is the exclusive responsibility of the
# application entry point (src/api/main.py).
logger = logging.getLogger("multi_search")

T = TypeVar("T")


def get_llm(model_name: Optional[str] = None, temperature: float = 0.7):
    """
    Centralized LLM constructor.
    Returns a LocalLLM that relies exclusively on Ollama.
    """
    from src.core.llm_client import LocalLLM

    local_model = model_name if model_name else settings.local_model_name

    return LocalLLM(
        local_model=local_model,
        temperature=temperature,
    )


def safe_call(
    func: Callable[..., T],
    max_retries: int = 3,
    delay: float = 1.0,
    *args,
    **kwargs,
) -> Optional[T]:
    """Manual retry wrapper for API calls (alternative to tenacity)."""
    last_exception = None
    for attempt in range(max_retries):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            last_exception = e
            logger.warning(
                "Attempt %d failed: %s. Retrying in %.1fs…", attempt + 1, e, delay
            )
            time.sleep(delay)
            delay *= 2

    logger.error("All %d attempts failed. Last error: %s", max_retries, last_exception)
    return None


def image_bytes_to_base64(
    image_bytes: bytes, max_size: tuple[int, int] = (224, 224)
) -> str:
    """Safely convert raw image bytes to a base64 string, downscaling it to max_size in-memory to prevent VLM timeouts."""
    try:
        img = Image.open(io.BytesIO(image_bytes))
        img.thumbnail(max_size)
        if img.mode in ("RGBA", "P"):
            img = img.convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return base64.b64encode(buf.getvalue()).decode("utf-8")
    except Exception as e:
        logger.error(
            f"Failed to downscale and base64 encode image: {e}. Falling back to raw conversion."
        )
        return base64.b64encode(image_bytes).decode("utf-8")


def image_path_to_base64(file_path: str, max_size: tuple[int, int] = (224, 224)) -> str:
    """Read an image file from disk or URL, downscale it, and return its base64 string."""
    try:
        if file_path.startswith("http"):
            import httpx

            resp = httpx.get(file_path, timeout=10.0)
            resp.raise_for_status()
            img = Image.open(io.BytesIO(resp.content))
        else:
            img = Image.open(file_path)
        img.thumbnail(max_size)
        if img.mode in ("RGBA", "P"):
            img = img.convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return base64.b64encode(buf.getvalue()).decode("utf-8")
    except Exception as e:
        logger.error(
            f"Failed to read, downscale and base64 encode image file {file_path}: {e}"
        )
        try:
            if file_path.startswith("http"):
                import httpx

                resp = httpx.get(file_path, timeout=10.0)
                resp.raise_for_status()
                return base64.b64encode(resp.content).decode("utf-8")
            with open(file_path, "rb") as f:
                return base64.b64encode(f.read()).decode("utf-8")
        except Exception as inner_e:
            logger.error(f"Fallback base64 encode failed for {file_path}: {inner_e}")
            return ""


def parse_price(price_str: Any) -> float:
    """Robustly extract numeric price from various string formats."""
    if not isinstance(price_str, str):
        if isinstance(price_str, (int, float)):
            return float(price_str)
        return 0.0
    nums = re.findall(r"\d+(?:,\d+)*(?:\.\d+)?", price_str)
    if nums:
        return float(nums[0].replace(",", ""))
    return 0.0


def get_llm_text(content: Any) -> str:
    """
    Safely extract text from an LLM response content.
    Handles strings, lists of strings, and LangChain/Gemini style parts lists.
    """
    if not content:
        return ""

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts = []
        for part in content:
            if isinstance(part, str):
                text_parts.append(part)
            elif isinstance(part, dict) and "text" in part:
                text_parts.append(str(part.get("text", "")))
        return "".join(text_parts)

    return str(content)


def limit_prompt_tokens(prompt: str, max_words: int = 55) -> str:
    """Ensure the prompt is under the CLIP 77 token limit by restricting word count."""
    if not prompt:
        return ""
    words = prompt.split()
    if len(words) > max_words:
        logger.warning(
            "Prompt truncated to %d words to comply with CLIP 77-token limit.",
            max_words,
        )
        return " ".join(words[:max_words])
    return prompt

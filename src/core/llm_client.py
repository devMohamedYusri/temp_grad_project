import logging
from typing import List, Union
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_ollama import ChatOllama
from src.core.config import settings

logger = logging.getLogger("multi_search.core.llm_client")


class LocalLLM:
    """
    Strictly uses the local model (Ollama) with no cloud fallback.
    """

    def __init__(
        self, local_model: str = settings.local_model_name, temperature: float = 0.7
    ):

        self.local_llm = ChatOllama(
            model=local_model,
            base_url=settings.ollama_base_url,
            temperature=temperature,
            timeout=300,  # 5 min max per inference (warm 26B ~45-90s)
            keep_alive=-1,  # NEVER evict from VRAM — prevents 4-min cold reload
            num_ctx=8192,
        )
        self.local_name = local_model

    def invoke(self, messages: Union[str, List[BaseMessage]], **kwargs) -> AIMessage:
        """Invoke primary local model."""

        try:
            logger.info(f"Attempting local inference with {self.local_name}...")
            if isinstance(messages, str):
                messages = [HumanMessage(content=messages)]

            response = self.local_llm.invoke(messages, **kwargs)

            if isinstance(response, AIMessage):
                response.additional_kwargs["model_source"] = f"Local: {self.local_name}"
                response.additional_kwargs["is_fallback"] = False
            return response

        except Exception as e:
            logger.error(
                f"Local model {self.local_name} failed: {e}. No fallback configured."
            )
            raise e

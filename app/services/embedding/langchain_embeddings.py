from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.embeddings import Embeddings
from langchain_core.pydantic_v1 import BaseModel, Field

logger = logging.getLogger(__name__)


class LlamaIndexEmbeddings(BaseModel, Embeddings):
    """LlamaIndex embedding models.

    基于本地API的文本嵌入模型实现。
    """

    client: Any = Field(default=None, exclude=True)  #: :meta private:
    async_client: Any = Field(default=None, exclude=True)  #: :meta private:
    model: str = "text-embedding-ada-002"
    api_base: Optional[str] = Field(default=None, alias="base_url")
    api_key: Optional[str] = Field(default=None, alias="api_key")
    request_timeout: Optional[float] = Field(default=None, alias="timeout")
    headers: Any = None
    model_kwargs: Dict[str, Any] = Field(default_factory=dict)

    class Config:
        """Configuration for this pydantic object."""
        allow_population_by_field_name = True

    def __init__(self, **kwargs):
        """初始化嵌入模型"""
        super().__init__(**kwargs)
        try:
            import openai
            if openai.__version__ >= "1.0.0":
                client_params = {
                    "api_key": self.api_key or "EMPTY",
                    "base_url": self.api_base,
                    "timeout": self.request_timeout,
                }
                self.client = openai.OpenAI(**client_params).embeddings
                self.async_client = openai.AsyncOpenAI(**client_params).embeddings
            else:
                openai.api_key = self.api_key or "EMPTY"
                openai.api_base = self.api_base
                self.client = openai.Embedding
        except ImportError:
            raise ImportError(
                "Could not import openai python package. "
                "Please install it with `pip install openai`."
            )

    @property
    def _invocation_params(self) -> Dict:
        """获取调用参数"""
        return {
            "model": self.model,
            "timeout": self.request_timeout,
            "headers": self.headers,
            **self.model_kwargs,
        }

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """获取文档的嵌入向量

        Args:
            texts: 要嵌入的文本列表

        Returns:
            文本嵌入向量列表
        """
        try:
            response = self.client.create(
                input=texts,
                **self._invocation_params,
            )
            return [data.embedding for data in response.data]
        except Exception as e:
            logger.error(f"文档嵌入失败: {str(e)}")
            raise

    def embed_query(self, text: str) -> List[float]:
        """获取查询文本的嵌入向量

        Args:
            text: 要嵌入的查询文本

        Returns:
            查询文本的嵌入向量
        """
        try:
            response = self.client.create(
                input=[text],
                **self._invocation_params,
            )
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"查询嵌入失败: {str(e)}")
            raise

    async def async_embed_documents(self, texts: List[str]) -> List[List[float]]:
        """异步获取文档的嵌入向量

        Args:
            texts: 要嵌入的文本列表

        Returns:
            文本嵌入向量列表
        """
        try:
            response = await self.async_client.create(
                input=texts,
                **self._invocation_params,
            )
            return [data.embedding for data in response.data]
        except Exception as e:
            logger.error(f"异步文档嵌入失败: {str(e)}")
            raise

    async def async_embed_query(self, text: str) -> List[float]:
        """异步获取查询文本的嵌入向量

        Args:
            text: 要嵌入的查询文本

        Returns:
            查询文本的嵌入向量
        """
        try:
            response = await self.async_client.create(
                input=[text],
                **self._invocation_params,
            )
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"异步查询嵌入失败: {str(e)}")
            raise
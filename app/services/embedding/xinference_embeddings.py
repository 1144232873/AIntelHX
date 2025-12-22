from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, model_validator
from langchain_core.embeddings import Embeddings
from tenacity import retry, stop_after_attempt, wait_exponential
import requests
import logging

logger = logging.getLogger(__name__)


class XinferenceEmbeddings(BaseModel, Embeddings):
    """Xinference文本嵌入服务集成"""

    base_url: str = Field(..., description="Xinference服务地址（含端口）")
    model_uid: str = Field(..., description="注册到Xinference的模型唯一标识")
    max_retries: int = Field(3, description="最大重试次数")
    timeout: float = Field(30.0, description="请求超时时间（秒）")
    api_key: Optional[str] = Field(None, description="可选认证密钥")
    prefix: str = Field("", description="文本前缀（用于特殊模型处理）")
    suffix: str = Field("", description="文本后缀（用于特殊模型处理）")

    class Config:
        arbitrary_types_allowed = True

    @classmethod
    @model_validator(mode='before')
    def validate_params(cls, values: Dict) -> Dict:
        """参数校验"""
        if not values.get("base_url"):
            raise ValueError("必须提供base_url参数")
        if not values.get("model_uid"):
            raise ValueError("必须提供model_uid参数")
        return values

    def __init__(self, **data: Any):
        super().__init__(**data)
        self._session = requests.Session()
        self._session.headers.update(self._build_headers())

    def _build_headers(self) -> Dict[str, str]:
        """构建请求头"""
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True
    )
    def _embed(self, texts: List[str]) -> List[List[float]]:
        """执行嵌入请求"""
        url = f"{self.base_url}/v1/embeddings"

        # 构造符合Xinference要求的请求体
        payload = {
            "model": self.model_uid,
            "input": [self.prefix + text + self.suffix for text in texts],
            "encoding_type": "float"  # 明确指定返回类型
        }

        try:
            response = self._session.post(
                url,
                json=payload,
                timeout=self.timeout
            )
            response.raise_for_status()

            # 解析Xinference特有响应格式
            result = response.json()
            if "data" not in result:
                raise ValueError("无效的响应格式")

            return [item["embedding"] for item in result["data"]]
        except requests.exceptions.RequestException as e:
            logger.error(f"请求失败: {str(e)}")
            raise

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """批量文档嵌入"""
        return self._embed(texts)

    def embed_query(self, text: str) -> List[float]:
        """单查询嵌入"""
        return self.embed_documents([text])[0]

    # 异步方法实现（需搭配异步HTTP客户端）
    async def async_embed_documents(self, texts: List[str]) -> List[List[float]]:
        """异步批量嵌入"""
        # 实现逻辑与同步方法类似，使用async/await
        # 需要替换为异步HTTP客户端如aiohttp
        raise NotImplementedError("异步支持待实现")

    async def async_embed_query(self, text: str) -> List[float]:
        """异步单查询嵌入"""
        return (await self.aembed_documents([text]))[0]

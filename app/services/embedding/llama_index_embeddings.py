from typing import List, Optional, Dict
from pydantic import BaseModel, Field
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from langchain_core.embeddings import Embeddings


class LlamaIndexEmbeddings(BaseModel, Embeddings):
    """基于LlamaIndex的本地嵌入模型"""

    model_name: str = Field(default="BAAI/bge-small-zh-v1.5",
                            description="本地嵌入模型名称或路径")
    model: HuggingFaceEmbedding = Field(default=None, exclude=True)
    embed_batch_size: int = Field(default=32,
                                  description="批量嵌入生成大小")
    device: str = Field(default="auto", description="计算设备 (cpu/cuda/auto)")

    def __init__(self, **data):
        super().__init__(**data)
        self._initialize_model()

    def _initialize_model(self):
        """初始化本地嵌入模型"""
        self.model = HuggingFaceEmbedding(
            model_name=self.model_name,
            embed_batch_size=self.embed_batch_size,
            device=self.device
        )

    def embed_documents(self, texts: List[str],
                        chunk_size: Optional[int] = None) -> List[List[float]]:
        """为文档生成嵌入"""
        return self.model.get_text_embedding_batch(texts)

    def embed_query(self, text: str) -> List[float]:
        """为查询生成嵌入"""
        return self.model.get_text_embedding(text)

    class Config:
        arbitrary_types_allowed = True
